"""V2 channel probe + negotiation tests (Role 2), all in simulation."""

import os

import numpy as np
import pytest

from common import (
    BASELINE_PROFILE,
    DecryptionError,
    FecLevel,
    FrameType,
    PhyProfile,
    SAMPLE_RATE,
    SymbolRate,
    TonePair,
    TransportError,
)
import phy
import probe
import transport

KEY = os.urandom(32)
FASTEST_QUIETEST = PhyProfile(TonePair.NEAR_ULTRASONIC, SymbolRate.FAST, FecLevel.LIGHT)


def awgn(snr_db, seed=0):
    rng = np.random.default_rng(seed)
    sigma = np.sqrt((0.8 ** 2 / 2) / 10 ** (snr_db / 10))
    return lambda x: (x + rng.normal(0, sigma, len(x))).astype(np.float32)


def lowpass(cutoff_hz):
    """A speaker/mic that can't reproduce the near-ultrasonic band."""
    def carry(x):
        spectrum = np.fft.rfft(x)
        spectrum[np.fft.rfftfreq(len(x), 1 / SAMPLE_RATE) > cutoff_hz] = 0
        return np.fft.irfft(spectrum, len(x)).astype(np.float32)
    return carry


def clean(x):
    return x


def lost(x):
    return np.zeros_like(x)


# --------------------------------------------------------------------------- #
# The three negotiation outcomes the plan asks for                             #
# --------------------------------------------------------------------------- #
def test_clean_channel_negotiates_the_faster_quieter_option():
    assert probe.negotiate(KEY, clean, clean) == (FASTEST_QUIETEST, FASTEST_QUIETEST)


def test_noisy_channel_falls_back_to_the_safe_baseline():
    noisy = awgn(-16, seed=1)
    assert probe.negotiate(KEY, noisy, clean) == (BASELINE_PROFILE, BASELINE_PROFILE)


def test_moderate_noise_keeps_speed_but_strengthens_fec():
    initiator, responder = probe.negotiate(KEY, awgn(-8, seed=2), clean)
    assert initiator == responder
    assert initiator.fec == FecLevel.STRONG
    assert initiator.rate == SymbolRate.FAST


def test_no_near_ultrasonic_response_negotiates_audible():
    initiator, responder = probe.negotiate(KEY, lowpass(15000), clean)
    assert initiator == responder == PhyProfile(TonePair.AUDIBLE, SymbolRate.FAST, FecLevel.LIGHT)


def test_negotiated_profile_actually_carries_data_on_that_channel():
    for channel in (clean, awgn(-8, seed=4), lowpass(15000)):
        agreed, _ = probe.negotiate(KEY, channel, clean)
        f = transport.build_fragment(FrameType.DATA_FRAGMENT, 1, 0, 1, os.urandom(475), KEY)
        assert phy.demodulate(channel(phy.modulate(f, agreed)), agreed) == f


# --------------------------------------------------------------------------- #
# Lost / forged messages                                                      #
# --------------------------------------------------------------------------- #
def test_unheard_probe_means_nobody_switches():
    assert probe.negotiate(KEY, lost, clean) == (BASELINE_PROFILE, BASELINE_PROFILE)


def test_lost_reply_leaves_initiator_at_baseline_and_responder_can_still_hear_it():
    initiator, responder = probe.negotiate(KEY, clean, lost)
    assert initiator == BASELINE_PROFILE
    assert responder == FASTEST_QUIETEST
    f = transport.build_fragment(FrameType.DATA_FRAGMENT, 1, 0, 1, b"hi", KEY)
    heard, at = phy.demodulate_any(phy.modulate(f, initiator), [responder, BASELINE_PROFILE])
    assert (heard, at) == (f, BASELINE_PROFILE)


def test_probe_under_a_different_key_is_rejected():
    _, signal = probe.build_probe(os.urandom(32))
    with pytest.raises(DecryptionError):
        probe.measure(signal, KEY)


def test_forged_reply_is_rejected():
    probe_id, signal = probe.build_probe(KEY)
    _, measurements = probe.measure(signal, KEY)
    worst = probe.build_reply(probe_id, BASELINE_PROFILE, measurements, os.urandom(32))
    with pytest.raises(DecryptionError):
        probe.parse_reply(worst, KEY, probe_id)


def test_reply_to_a_different_probe_is_rejected():
    probe_id, signal = probe.build_probe(KEY)
    profile, reply, _ = probe.respond(signal, KEY)
    with pytest.raises(TransportError):
        probe.parse_reply(reply, KEY, probe_id ^ 1)


def test_a_data_frame_is_not_a_probe():
    f = transport.build_fragment(FrameType.DATA_FRAGMENT, 1, 0, 1, b"x", KEY)
    with pytest.raises(TransportError):
        probe.measure(phy.modulate(f, BASELINE_PROFILE), KEY)


# --------------------------------------------------------------------------- #
# Measurements                                                                #
# --------------------------------------------------------------------------- #
def test_measurements_track_snr_and_round_trip_through_the_reply():
    probe_id, signal = probe.build_probe(KEY)
    _, quiet = probe.measure(signal, KEY)
    _, loud = probe.measure(awgn(0, seed=5)(signal), KEY)
    assert len(quiet) == len(probe.CANDIDATES)
    for q, n in zip(quiet, loud):
        assert q.found and n.found
        assert q.bit_errors == 0
        assert q.contrast_db > n.contrast_db + 20
        assert q.noise_dbfs < -200 < n.noise_dbfs

    reply = probe.build_reply(probe_id, FASTEST_QUIETEST, loud, KEY)
    profile, echoed = probe.parse_reply(reply, KEY, probe_id)
    assert profile == FASTEST_QUIETEST
    for a, b in zip(loud, echoed):
        assert (a.tone_pair, a.rate, a.found, a.bit_errors) == (b.tone_pair, b.rate, b.found, b.bit_errors)
        assert b.contrast_db == pytest.approx(a.contrast_db, abs=0.01)


def test_choose_profile_policy():
    def m(t, r, errors, contrast, found=True):
        return probe.Measurement(t, r, found, errors, contrast, -60.0)

    A, U, S, F = TonePair.AUDIBLE, TonePair.NEAR_ULTRASONIC, SymbolRate.SLOW, SymbolRate.FAST
    assert probe.choose_profile([]) == BASELINE_PROFILE
    assert probe.choose_profile([m(U, F, 0, 40, found=False)]) == BASELINE_PROFILE
    # same speed and FEC: the quieter pair wins
    assert probe.choose_profile([m(A, F, 0, 40), m(U, F, 0, 40)]) == FASTEST_QUIETEST
    # a clean audible FAST beats a marginal ultrasonic FAST (LIGHT > STRONG throughput)
    assert probe.choose_profile([m(A, F, 0, 40), m(U, F, 3, 12)]) == PhyProfile(A, F, FecLevel.LIGHT)
    # too many errors anywhere -> baseline
    assert probe.choose_profile([m(A, S, 20, 9), m(U, F, 50, 5)]) == BASELINE_PROFILE


def test_probe_still_negotiates_fast_and_quiet_under_clock_drift():
    from tests.test_phy import clock_skew

    def skewed(x):
        return clock_skew(x, 400)
    assert probe.negotiate(KEY, skewed, skewed) == (FASTEST_QUIETEST, FASTEST_QUIETEST)
