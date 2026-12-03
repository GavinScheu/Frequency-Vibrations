"""Tests for bands.py profile definitions."""
import bands
from common import F0, F1, SAMPLE_RATE, SYMBOL_SECONDS


def test_v1_profile_matches_common():
    p = bands.V1_AUDIBLE
    assert p.tones == (float(F0), float(F1))
    assert p.symbol_seconds == SYMBOL_SECONDS
    assert p.samples_per_symbol == round(SAMPLE_RATE * SYMBOL_SECONDS)
    assert p.bitrate == 1 / SYMBOL_SECONDS
    assert not p.is_near_ultrasonic
    assert p.band_label == "audible"


def test_near_ultrasonic_flagged():
    p = bands.NEAR_ULTRASONIC
    assert p.is_near_ultrasonic
    assert p.band_label == "near-ultrasonic"
    assert min(p.tones) >= bands.NEAR_ULTRASONIC_LOW_HZ


def test_registry_and_lookup():
    assert bands.get_profile("v1-audible") is bands.V1_AUDIBLE
    for name, p in bands.PROFILES.items():
        assert p.name == name
    try:
        bands.get_profile("nope")
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError for unknown profile")


def test_all_tone_frequencies_sorted_unique():
    freqs = bands.all_tone_frequencies()
    assert freqs == sorted(set(freqs))
    assert 2000.0 in freqs and 17000.0 in freqs
