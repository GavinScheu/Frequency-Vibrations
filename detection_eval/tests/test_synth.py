"""Tests for synth.py signal generators."""
import numpy as np

import bands
import synth
from common import SAMPLE_RATE
from framing import frame


def test_fsk_modulate_shape_and_range():
    sig = synth.fsk_modulate(frame(bytes(32)), bands.V1_AUDIBLE)
    assert sig.dtype == np.float32
    assert sig.ndim == 1
    assert np.all(np.isfinite(sig))
    assert np.max(np.abs(sig)) <= 1.0
    # Lead silence is present.
    assert np.allclose(sig[: int(0.4 * SAMPLE_RATE)], 0.0)


def test_fsk_rejects_non_binary():
    tri = bands.Profile("tri", (1000.0, 2000.0, 3000.0), 0.01)
    try:
        synth.fsk_modulate(frame(bytes(32)), tri)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for non-binary FSK")


def test_add_noise_lowers_snr():
    clean = synth.fsk_modulate(frame(bytes(32)), bands.V1_AUDIBLE)
    rng = np.random.default_rng(0)
    noisy = synth.add_noise_at_snr(clean, 10, rng)
    assert noisy.shape == clean.shape
    # Noise is added in the silent lead, where the clean signal is ~0.
    assert np.std(noisy[: int(0.3 * SAMPLE_RATE)]) > 1e-4


def test_negatives_are_finite_and_bounded():
    rng = np.random.default_rng(1)
    for kind in synth.NEGATIVE_KINDS:
        sig = synth.make_negative(kind, 1.0, rng)
        assert sig.dtype == np.float32
        assert np.all(np.isfinite(sig))
        assert np.max(np.abs(sig)) <= 1.0 + 1e-6
        assert len(sig) == int(SAMPLE_RATE * 1.0)
