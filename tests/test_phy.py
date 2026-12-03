"""V2 PHY tests (Role 2): every profile in simulation, FEC over audio, classic = V1."""

import itertools
import os

import numpy as np
import pytest

from common import (
    BASELINE_PROFILE,
    CLASSIC_PROFILE,
    DemodulationError,
    FecLevel,
    FramingError,
    MAX_BODY,
    MAX_FRAME_SECONDS,
    PhyProfile,
    SAMPLE_RATE,
    SymbolRate,
    TonePair,
)
from framing import frame
import demod
import modem
import phy

ALL_PROFILES = [PhyProfile(t, r, f) for t, r, f in itertools.product(TonePair, SymbolRate, FecLevel)]


def _ids(p):
    return f"{p.tone_pair.name}-{p.rate.name}-{p.fec.name}"


def awgn(x, snr_db, seed=0):
    """Add white noise at ``snr_db`` relative to the tone power (0.8 peak sine)."""
    rng = np.random.default_rng(seed)
    noise_power = (0.8 ** 2 / 2) / 10 ** (snr_db / 10)
    return (x + rng.normal(0, np.sqrt(noise_power), len(x))).astype(np.float32)


def test_profile_codes_round_trip_and_reject_garbage():
    codes = {p.code for p in ALL_PROFILES}
    assert len(codes) == len(ALL_PROFILES)
    for p in ALL_PROFILES:
        assert PhyProfile.from_code(p.code) == p
    for bad in (0x03, 0x0C | 0x03, 0x40, 0x2F, 0x100):
        with pytest.raises(ValueError):
            PhyProfile.from_code(bad)


def test_every_tone_has_whole_cycles_and_orthogonal_spacing():
    for t, r in itertools.product(TonePair, SymbolRate):
        p = PhyProfile(t, r, FecLevel.NONE)
        f0, f1 = p.tones
        assert (f0 * p.symbol_seconds).is_integer() and (f1 * p.symbol_seconds).is_integer()
        assert ((f1 - f0) * p.symbol_seconds).is_integer()


@pytest.mark.parametrize("profile", ALL_PROFILES, ids=_ids)
def test_every_profile_round_trips_clean(profile):
    f = frame(os.urandom(300))
    rec = phy.receive(phy.modulate(f, profile), profile)
    assert rec.frame == f
    assert rec.corrected == 0


@pytest.mark.parametrize("profile", ALL_PROFILES, ids=_ids)
def test_every_profile_round_trips_with_noise_and_offset(profile):
    f = frame(os.urandom(120))
    lead = np.zeros(1234, dtype=np.float32)  # not a multiple of any symbol length
    samples = awgn(np.concatenate([lead, phy.modulate(f, profile)]), 0, seed=profile.code)
    assert phy.demodulate(samples, profile) == f


def test_receive_reports_exact_frame_end():
    for profile in (BASELINE_PROFILE, PhyProfile(TonePair.NEAR_ULTRASONIC, SymbolRate.FAST, FecLevel.LIGHT)):
        f = frame(os.urandom(64))
        bits = phy.frame_bits(f, profile)
        rec = phy.receive(phy.modulate(f, profile), profile)
        assert rec.end == int(SAMPLE_RATE * 0.5) + len(bits) * profile.samples_per_symbol


def test_near_ultrasonic_has_no_audible_band_energy():
    f = frame(os.urandom(64))
    p = PhyProfile(TonePair.NEAR_ULTRASONIC, SymbolRate.SLOW, FecLevel.STRONG)
    spectrum = np.abs(np.fft.rfft(phy.modulate(f, p))) ** 2
    freqs = np.fft.rfftfreq(len(spectrum) * 2 - 2, 1 / SAMPLE_RATE)
    assert spectrum[freqs < 15000].sum() / spectrum.sum() < 0.01


# --------------------------------------------------------------------------- #
# Classic mode is V1 on the wire                                               #
# --------------------------------------------------------------------------- #
def test_classic_profile_is_v1_sample_for_sample():
    f = frame(os.urandom(200))
    np.testing.assert_array_equal(phy.modulate(f, CLASSIC_PROFILE), modem.modulate(f))


def test_classic_profile_interoperates_with_v1_demod():
    f = frame(os.urandom(200))
    assert demod.demodulate(phy.modulate(f, CLASSIC_PROFILE)) == f
    assert phy.demodulate(modem.modulate(f), CLASSIC_PROFILE) == f


def test_classic_matches_reference_wav():
    reference = modem.read_wav("reference.wav")
    assert phy.demodulate(reference, CLASSIC_PROFILE) == frame(bytes(range(32)))


# --------------------------------------------------------------------------- #
# FEC + interleaving against audio-level damage                               #
# --------------------------------------------------------------------------- #
def _burst(samples, profile, start_symbol, symbols, seed=1):
    """Overwrite ``symbols`` symbols of the frame with loud broadband noise."""
    rng = np.random.default_rng(seed)
    out = samples.copy()
    sps = profile.samples_per_symbol
    lo = int(SAMPLE_RATE * 0.5) + start_symbol * sps
    out[lo:lo + symbols * sps] = rng.normal(0, 1.0, symbols * sps)
    return out


def _decodes(samples, profile, expected) -> bool:
    try:
        return phy.demodulate(samples, profile) == expected
    except (DemodulationError, FramingError):
        return False


def test_strong_fec_survives_a_half_second_burst_that_kills_uncoded():
    f = frame(os.urandom(MAX_BODY))
    burst = 50  # 0.5 s at 100 bit/s = 50 symbols, mid-body
    start = 24 + 8 * 40 + 300
    assert not _decodes(_burst(phy.modulate(f, CLASSIC_PROFILE), CLASSIC_PROFILE, start, burst),
                        CLASSIC_PROFILE, f)
    rec = phy.receive(_burst(phy.modulate(f, BASELINE_PROFILE), BASELINE_PROFILE, start, burst),
                      BASELINE_PROFILE)
    assert rec.frame == f
    assert rec.corrected > 0


def test_strong_fec_survives_a_long_burst_thanks_to_interleaving():
    f = frame(os.urandom(MAX_BODY))
    burst = 8 * 100  # 100 bytes in a row: ~6 per block across 16 blocks
    rec = phy.receive(_burst(phy.modulate(f, BASELINE_PROFILE), BASELINE_PROFILE, 24 + 8 * 40, burst),
                      BASELINE_PROFILE)
    assert rec.frame == f


def test_light_fec_corrects_scattered_errors_that_break_uncoded():
    # Deterministic frame and noise: at -10 dB a fast audible link sees a few
    # byte errors per frame (39/40 random frames recover; see the PR notes).
    f = frame(np.random.default_rng(9).bytes(MAX_BODY))
    uncoded = PhyProfile(TonePair.AUDIBLE, SymbolRate.FAST, FecLevel.NONE)
    light = PhyProfile(TonePair.AUDIBLE, SymbolRate.FAST, FecLevel.LIGHT)
    assert not _decodes(awgn(phy.modulate(f, uncoded), -10, seed=3), uncoded, f)
    rec = phy.receive(awgn(phy.modulate(f, light), -10, seed=3), light)
    assert rec.frame == f and rec.corrected > 0


# --------------------------------------------------------------------------- #
# Misc                                                                        #
# --------------------------------------------------------------------------- #
def test_wav_round_trip(tmp_path):
    f = frame(os.urandom(100))
    p = PhyProfile(TonePair.NEAR_ULTRASONIC, SymbolRate.FAST, FecLevel.LIGHT)
    path = str(tmp_path / "v2.wav")
    modem.write_wav(path, phy.modulate(f, p))
    assert phy.demodulate(modem.read_wav(path), p) == f


def test_wrong_profile_does_not_decode():
    f = frame(os.urandom(100))
    s = phy.modulate(f, PhyProfile(TonePair.NEAR_ULTRASONIC, SymbolRate.SLOW, FecLevel.STRONG))
    with pytest.raises((DemodulationError, FramingError)):
        phy.demodulate(s, BASELINE_PROFILE)


def test_demodulate_any_falls_back_to_baseline():
    f = frame(os.urandom(100))
    chosen = PhyProfile(TonePair.NEAR_ULTRASONIC, SymbolRate.FAST, FecLevel.LIGHT)
    assert phy.demodulate_any(phy.modulate(f, BASELINE_PROFILE), [chosen, BASELINE_PROFILE]) == (f, BASELINE_PROFILE)
    assert phy.demodulate_any(phy.modulate(f, chosen), [chosen, BASELINE_PROFILE]) == (f, chosen)
    with pytest.raises(DemodulationError):
        phy.demodulate_any(np.zeros(SAMPLE_RATE, dtype=np.float32), [chosen, BASELINE_PROFILE])


def test_silence_and_garbage_raise_cleanly():
    with pytest.raises(DemodulationError):
        phy.demodulate(np.zeros(SAMPLE_RATE * 2, dtype=np.float32))
    with pytest.raises(DemodulationError):
        phy.demodulate(np.zeros((2, 10)))
    with pytest.raises(DemodulationError):
        phy.demodulate(np.array([np.nan] * 10))


def test_max_frame_seconds():
    assert phy.max_frame_seconds(CLASSIC_PROFILE) == pytest.approx(MAX_FRAME_SECONDS)
    fast = PhyProfile(TonePair.AUDIBLE, SymbolRate.FAST, FecLevel.NONE)
    assert phy.max_frame_seconds(fast) == pytest.approx(MAX_FRAME_SECONDS / 2)
    assert phy.max_frame_seconds(BASELINE_PROFILE) > MAX_FRAME_SECONDS
