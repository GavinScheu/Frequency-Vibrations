"""Tests for detector.py -- the covert-channel signature detector."""
import os

import numpy as np

import bands
import detector as D
import synth
from framing import frame

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def test_detects_real_v1_transmission():
    """The committed reference.wav is a genuine v1 transmission -> must fire,
    with narrowband + switching, two tones near 2000/3000 Hz."""
    r = D.detect_file(os.path.join(REPO, "reference.wav"))
    assert r.detected
    assert r.narrowband_detected and r.switching_detected
    assert not r.ultrasonic_detected
    assert len(r.tones_hz) == 2


def test_detects_synth_positive_both_bands():
    rng = np.random.default_rng(0)
    body = frame(rng.bytes(64))
    for profile in (bands.V1_AUDIBLE, bands.NEAR_ULTRASONIC):
        r = D.detect(synth.fsk_modulate(body, profile))
        assert r.detected, profile.name
    # The ultrasonic signature fires only in the ultrasonic band.
    r_us = D.detect(synth.fsk_modulate(body, bands.NEAR_ULTRASONIC))
    assert r_us.ultrasonic_detected


def test_negatives_stay_clear():
    rng = np.random.default_rng(3)
    for kind in ("room", "speech", "music", "white"):
        r = D.detect(synth.make_negative(kind, 4.0, rng))
        assert not r.detected, f"{kind} false-positive (score {r.score:.2f})"


def test_music_trips_narrowband_but_not_switching():
    """Music has sustained tones (narrowband) but slow note changes, so the
    switching signature -- and the aggregate -- must stay low."""
    rng = np.random.default_rng(5)
    r = D.detect(synth.make_negative("music", 5.0, rng))
    assert not r.switching_detected
    assert not r.detected


def test_silence_and_short_input_safe():
    assert not D.detect(np.zeros(48000, dtype=np.float32)).detected
    # Shorter than one FFT frame must not raise.
    assert not D.detect(np.zeros(100, dtype=np.float32)).detected


def test_score_decreases_with_noise():
    rng = np.random.default_rng(7)
    clean = synth.fsk_modulate(frame(rng.bytes(64)), bands.V1_AUDIBLE)
    hi = D.detect(clean).score
    lo = D.detect(synth.add_noise_at_snr(clean, 0, rng)).score
    assert hi >= lo


def test_detector_is_content_blind():
    """detect() takes only samples -- no key, no decode -- and still fires."""
    rng = np.random.default_rng(9)
    r = D.detect(synth.fsk_modulate(frame(rng.bytes(100)), bands.V1_AUDIBLE))
    assert r.detected
