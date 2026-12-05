"""V2 session tests: the live protocol (handshake -> probe -> ARQ transfer) run
end to end over LoopbackLink, with individual transmissions lost on purpose."""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from common import BASELINE_PROFILE, HandshakeStep, SAMPLE_RATE, TransportError
from crypto import PakeError
from framing import frame
import phy
import session as S

PASSWORD = "orange-kettle-42"
NEGOTIATED = phy.parse_profile("ultrasonic-fast-light")


def drop_nth(*numbers):
    """A channel that loses the given transmissions (1-based) of one side."""
    count = {"n": 0}

    def channel(samples):
        count["n"] += 1
        return None if count["n"] in numbers else samples
    return channel


def run_pair(forward=None, reverse=None, data=b"x" * 1200, password=PASSWORD,
             responder_password=None, timing=S.LOOPBACK_TIMING):
    """Initiator in this thread, responder in another; returns both outcomes."""
    a, b = S.LoopbackLink.pair(forward, reverse, timing)

    def responder():
        s, link = S.respond(b, responder_password or password)
        return S.receive_file(link, s), s

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(responder)
        s = S.initiate(a, password)
        sent = S.send_file(a, s, data)
        received, s_b = future.result()
    return sent, s, received, s_b


# --------------------------------------------------------------------------- #
# Happy path                                                                  #
# --------------------------------------------------------------------------- #
def test_password_session_negotiates_and_transfers():
    data = os.urandom(2000)
    sent, s_a, received, s_b = run_pair(data=data)
    assert sent and received == data
    assert s_a.key == s_b.key and len(s_a.key) == 32
    assert s_a.profile == s_b.profile == NEGOTIATED


def test_every_session_gets_a_fresh_key():
    _, first, _, _ = run_pair(data=b"one")
    _, second, _, _ = run_pair(data=b"two")
    assert first.key != second.key


def test_loopback_transfer_helper_with_static_key_and_loss():
    data = os.urandom(3000)
    out, s = S.loopback_transfer(data, key=os.urandom(32), data_channel=drop_nth(2, 5))
    assert out == data and s.profile == NEGOTIATED


def test_fixed_profile_skips_the_probe():
    out, s = S.loopback_transfer(b"hello", password=PASSWORD, profile=BASELINE_PROFILE)
    assert out == b"hello" and s.profile == BASELINE_PROFILE


# --------------------------------------------------------------------------- #
# Wrong password: no key, no data phase                                       #
# --------------------------------------------------------------------------- #
def test_wrong_password_fails_cleanly_on_both_sides():
    a, b = S.LoopbackLink.pair()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(S.respond, b, "a different password")
        with pytest.raises(PakeError):
            S.initiate(a, PASSWORD)
        with pytest.raises(PakeError):
            future.result()
    assert a.inbox.empty()  # nothing further was sent: no probe, no data


def test_empty_password_is_refused():
    a, _ = S.LoopbackLink.pair()
    with pytest.raises(ValueError):
        S.initiate(a, "")


def test_initiator_alone_times_out():
    fast = S.Timing(end_of_turn=0.05, margin=0.1, first_contact=0.5)
    a, _ = S.LoopbackLink.pair(timing=fast)
    with pytest.raises(TransportError):
        S.initiate(a, PASSWORD)


def test_responder_alone_times_out():
    fast = S.Timing(end_of_turn=0.05, margin=0.1, first_contact=0.5)
    _, b = S.LoopbackLink.pair(timing=fast)
    with pytest.raises(TransportError):
        S.respond(b, PASSWORD)


# --------------------------------------------------------------------------- #
# Each setup message lost once                                                #
# Initiator sends: 1 share, 2 confirm, 3 probe, 4.. data. Responder sends:     #
# 1 share+confirm, 2 probe reply, 3 ACK.                                       #
# --------------------------------------------------------------------------- #
def test_lost_initiator_share_is_retried():
    sent, s_a, received, s_b = run_pair(forward=drop_nth(1))
    assert sent and s_a.key == s_b.key


def test_lost_responder_share_is_retried():
    sent, s_a, received, s_b = run_pair(reverse=drop_nth(1))
    assert sent and s_a.key == s_b.key


def test_lost_confirmation_is_implied_by_the_probe():
    sent, s_a, received, s_b = run_pair(forward=drop_nth(2))
    assert sent and s_a.key == s_b.key
    assert s_a.profile == s_b.profile == NEGOTIATED  # the whole probe was replayed


def test_lost_probe_still_transfers_at_baseline():
    sent, s_a, received, s_b = run_pair(forward=drop_nth(3))
    assert sent
    assert s_a.profile == s_b.profile == BASELINE_PROFILE


def test_lost_probe_reply_leaves_sides_on_different_profiles_but_still_works():
    data = os.urandom(1000)
    sent, s_a, received, s_b = run_pair(reverse=drop_nth(2), data=data)
    assert sent and received == data
    assert s_a.profile == BASELINE_PROFILE and s_b.profile == NEGOTIATED


def test_receiver_speaker_without_near_ultrasonic_still_acks():
    """Regression (first live test): the probe measures only A -> B. When B's
    speaker can't reproduce 17-19 kHz, ACKs sent at the negotiated profile never
    reached A, which resent the file for all 8 ARQ rounds. Replies now go at
    the baseline."""
    def no_near_ultrasonic(x):
        spectrum = np.fft.rfft(x)
        spectrum[np.fft.rfftfreq(len(x), 1 / SAMPLE_RATE) > 15000] = 0
        return np.fft.irfft(spectrum, len(x)).astype(np.float32)

    data = os.urandom(900)
    sent, s_a, received, _ = run_pair(reverse=no_near_ultrasonic, data=data)
    assert s_a.profile == NEGOTIATED   # the forward path really is near-ultrasonic
    assert sent and received == data


def test_lost_ack_is_answered_again():
    data = os.urandom(600)
    sent, _, received, _ = run_pair(reverse=drop_nth(3), data=data)
    assert sent and received == data


def test_lost_data_fragments_are_resent():
    data = os.urandom(2500)
    sent, _, received, _ = run_pair(forward=drop_nth(4, 6, 7), data=data)
    assert sent and received == data


# --------------------------------------------------------------------------- #
# Handshake frames                                                            #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("payload", [b"", b"x" * 10, b"y" * 97])
def test_handshake_frame_round_trip(payload):
    step, out = S.parse_handshake(S.handshake_frame(HandshakeStep.RESPONDER_SHARE, payload))
    assert (step, out) == (HandshakeStep.RESPONDER_SHARE, payload)


def test_non_handshake_frames_are_rejected():
    with pytest.raises(TransportError):
        S.parse_handshake(frame(bytes([5, 0, 0, 1]) + bytes(40)))  # DATA_FRAGMENT type byte
    with pytest.raises(TransportError):
        S.parse_handshake(frame(bytes([2, 9, 0, 0]) + bytes(40)))  # unknown step


# --------------------------------------------------------------------------- #
# Energy gate (the AudioLink's capture logic)                                  #
# --------------------------------------------------------------------------- #
BLOCK = 1024


def blocks(seconds, level, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * SAMPLE_RATE / BLOCK)
    return [rng.normal(0, level, BLOCK).astype(np.float32) for _ in range(n)]


def feed_all(gate, stream):
    return [out for b in stream if (out := gate.feed(b)) is not None]


def test_gate_splits_transmissions_on_silence():
    gate = S.Gate(threshold=0.05, hang_seconds=0.8)
    stream = blocks(1, 0.001) + blocks(2, 0.5) + blocks(1.5, 0.001) + blocks(1, 0.5) + blocks(1, 0.001)
    found = feed_all(gate, stream)
    assert len(found) == 2
    assert len(found[0]) / SAMPLE_RATE == pytest.approx(2 + 0.8 + 0.3, abs=0.1)  # signal + hang + pre-roll


def test_gate_keeps_internal_short_gaps_together():
    gate = S.Gate(threshold=0.05, hang_seconds=0.8)
    stream = blocks(0.5, 0.001) + blocks(1, 0.5) + blocks(0.1, 0.001) + blocks(1, 0.5) + blocks(1, 0.001)
    assert len(feed_all(gate, stream)) == 1


def test_gate_discards_clicks_and_caps_runaway_noise():
    gate = S.Gate(threshold=0.05, hang_seconds=0.5, max_seconds=3.0)
    assert feed_all(gate, blocks(0.5, 0.001) + blocks(0.05, 0.5) + blocks(1, 0.001)) == []
    capped = feed_all(gate, blocks(10, 0.5))
    assert capped and all(len(c) / SAMPLE_RATE <= 3.1 for c in capped)


def test_gate_captures_a_real_frame_that_decodes():
    f = frame(os.urandom(64))
    signal = np.concatenate([np.zeros(SAMPLE_RATE, np.float32), phy.modulate(f, BASELINE_PROFILE),
                             np.zeros(SAMPLE_RATE, np.float32)])
    gate = S.Gate(threshold=0.05)
    found = feed_all(gate, [signal[i:i + BLOCK] for i in range(0, len(signal), BLOCK)])
    assert len(found) == 1
    assert phy.demodulate(found[0], BASELINE_PROFILE) == f


def test_whole_session_over_two_drifting_sound_cards():
    """Both directions skewed the way the first Mac/Windows test measured."""
    from tests.test_phy import clock_skew

    data = os.urandom(1500)
    sent, s_a, received, s_b = run_pair(forward=lambda x: clock_skew(x, 263),
                                        reverse=lambda x: clock_skew(x, -263), data=data)
    assert sent and received == data
    assert s_a.profile == s_b.profile == NEGOTIATED


# --------------------------------------------------------------------------- #
# Second live test: miscalibrated gate cut the reply short; retry talked over it #
# --------------------------------------------------------------------------- #
def test_noise_floor_ignores_a_keystroke_during_calibration():
    room = blocks(1, 0.006, seed=3)
    room[10:13] = blocks(0.07, 0.2, seed=4)   # the Enter key
    plain = float(np.sqrt(np.mean(np.concatenate(room) ** 2)))
    assert plain > 0.02                         # what the old calibration saw
    assert S.noise_floor(room) == pytest.approx(0.006, rel=0.15)


def test_gate_stays_open_while_a_weak_signal_dips_below_threshold():
    """A reply hovering around the threshold must come out as one capture."""
    signal = blocks(2, 0.06, seed=5) + blocks(1, 0.035, seed=6) + blocks(2, 0.06, seed=7)
    stream = blocks(0.5, 0.006) + signal + blocks(1.5, 0.006)
    assert len(feed_all(S.Gate(threshold=0.043), stream)) == 1
    assert len(feed_all(S.Gate(threshold=0.043, release=1.0), stream)) == 2   # the old behaviour


def _link_with(stream, threshold=0.02):
    link = S.AudioLink(verbose=False)
    link.gate = S.Gate(threshold)
    for b in stream:
        link._q.put(b)
    return link


def test_listen_before_talk_waits_out_the_other_sides_transmission():
    busy, quiet = blocks(2, 0.1, seed=8), blocks(2, 0.005, seed=9)
    link = _link_with(busy + quiet)
    link._wait_for_quiet()
    consumed = len(busy) + len(quiet) - link._q.qsize()
    quiet_needed = int(np.ceil(link.QUIET_BEFORE_TALK * SAMPLE_RATE / BLOCK))
    assert consumed == len(busy) + quiet_needed


def test_listen_before_talk_is_quick_on_a_quiet_channel():
    link = _link_with(blocks(2, 0.005, seed=10))
    link._wait_for_quiet()
    assert link._q.qsize() == len(blocks(2, 0.005)) - int(np.ceil(link.QUIET_BEFORE_TALK * SAMPLE_RATE / BLOCK))


# --------------------------------------------------------------------------- #
# Third live test: the file was complete, but noise during the wait for       #
# resends kept the receiver going and Ctrl-C landed before it was saved        #
# --------------------------------------------------------------------------- #
def test_receiver_hands_over_the_file_before_waiting_for_resends():
    a, b = S.LoopbackLink.pair()
    key = os.urandom(32)
    events = []

    def responder():
        s = S.Session(key, BASELINE_PROFILE)
        return S.receive_file(b, s, log=events.append, on_complete=lambda d: events.append(("saved", d)))

    data = os.urandom(300)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(responder)
        assert S.send_file(a, S.Session(key, BASELINE_PROFILE), data)
        assert future.result() == data
    saved_at = next(i for i, e in enumerate(events) if isinstance(e, tuple))
    assert events[saved_at] == ("saved", data)
    assert saved_at == len(events) - 1   # nothing after it: no spurious re-ACK


def test_noise_after_the_ack_does_not_trigger_a_re_ack():
    a, b = S.LoopbackLink.pair()
    key = os.urandom(32)
    data = os.urandom(200)
    sent_by_receiver = []
    b_transmit = b.transmit
    b.transmit = lambda x: (sent_by_receiver.append(len(x)), b_transmit(x))

    def noisy_sender():
        assert S.send_file(a, S.Session(key, BASELINE_PROFILE), data)
        a.transmit(np.random.default_rng(0).normal(0, 0.3, SAMPLE_RATE).astype(np.float32))  # a bump

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(noisy_sender)
        assert S.receive_file(b, S.Session(key, BASELINE_PROFILE)) == data
        future.result()
    assert len(sent_by_receiver) == 1   # exactly one ACK


def test_gate_ignores_low_frequency_thumps_but_hears_our_tones():
    t = np.arange(BLOCK) / SAMPLE_RATE
    thump = [(0.4 * np.sin(2 * np.pi * 120 * t)).astype(np.float32)] * 20       # loud, 120 Hz
    tone = [(0.05 * np.sin(2 * np.pi * 2000 * t)).astype(np.float32)] * 20      # quiet, 2 kHz
    quiet = blocks(1.5, 0.002)
    gate = S.Gate(threshold=0.02)
    assert feed_all(gate, quiet + thump + quiet) == []
    assert len(feed_all(gate, quiet + tone + quiet)) == 1
    assert S.band_level(tone[0]) == pytest.approx(S.rms(tone[0]), rel=0.05)
    assert S.band_level(thump[0]) < 0.01 * S.rms(thump[0])


def test_zero_gaps_counts_only_dropouts_inside_a_transmission():
    tone = (0.1 * np.sin(2 * np.pi * 2000 * np.arange(48000) / SAMPLE_RATE)).astype(np.float32)
    quiet = np.zeros(4800, np.float32)                     # quantized room silence
    glitch = np.concatenate([quiet, tone[:24000], np.zeros(480, np.float32), tone[24000:], quiet])
    assert S.zero_gaps(glitch, 0.003) == 1
    assert S.zero_gaps(np.concatenate([quiet, tone, quiet]), 0.003) == 0


def test_loopback_timeouts_do_not_count_the_peers_computing_time():
    """Windows run of the suite: a slower CPU made the peer's demodulation
    outlast the loopback timeouts. Only idle time counts, as over the air."""
    a, b = S.LoopbackLink.pair()

    def slow_peer():
        end = time.perf_counter() + 1.0
        while time.perf_counter() < end:   # 1 s of CPU work, e.g. demodulating
            pass
        b.transmit(np.ones(10, np.float32))

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(slow_peer)
        assert a.capture(timeout=0.3) is not None

    start = time.monotonic()
    assert a.capture(timeout=0.3) is None   # an idle peer still times out on time
    assert time.monotonic() - start < 1.0
