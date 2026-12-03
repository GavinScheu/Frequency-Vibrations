"""
synth.py -- Role 4 (Brett): signal synthesizers for the detector corpus.

Two jobs:

1. Synthesize a covert-channel transmission for ANY profile (bands.Profile),
   including the near-ultrasonic band that Role 2's modem does not implement yet.
   This lets the detector and the audible-vs-ultrasonic comparison be built and
   validated now. For the live V1 audible profile, prefer the REAL transmitter
   (`modem.modulate`) via corpus.py -- this synthesizer matches its structure
   (preamble + sync + continuous-phase FSK + fades + lead/tail silence) so an
   ultrasonic positive carries the same signature the detector keys on.

2. Synthesize negatives -- room noise, speech-like, and music-like audio -- so
   the false-positive measurement can run without shipping copyrighted audio.
   For the real report, drop genuine recordings into the corpus negatives folder
   (corpus.py loads those in preference to these). Music-like audio is included
   as a deliberately HARD negative: it has sustained narrowband harmonics, which
   is exactly what should stress a narrowband-energy detector.

Everything returns mono float32 in [-1, 1] at common.SAMPLE_RATE.
"""

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import SAMPLE_RATE  # noqa: E402
from bands import DEFAULT_PROFILE, PREAMBLE_SYNC_BITS, Profile  # noqa: E402

FS = SAMPLE_RATE
_PEAK = 0.8
_FADE_MS = 5.0
_LEAD_S = 0.5
_TAIL_S = 0.5


# --------------------------------------------------------------------------- #
# Covert-channel positive (FSK) for an arbitrary profile                      #
# --------------------------------------------------------------------------- #
def fsk_modulate(frame_bytes: bytes, profile: Profile = DEFAULT_PROFILE) -> np.ndarray:
    """Continuous-phase FSK of preamble + sync + frame bytes for `profile`.

    Mirrors modem.modulate but is parameterized by tones/rate so it can render
    bands the live modem cannot. Binary FSK only (len(profile.tones) == 2),
    which matches V1 and the V2 plan's tone *pairs*.
    """
    if len(profile.tones) != 2:
        raise ValueError("fsk_modulate currently supports binary FSK (two tones)")
    f_lo, f_hi = profile.tones
    spb = profile.samples_per_symbol

    body_bits = np.unpackbits(np.frombuffer(frame_bytes, dtype=np.uint8))
    bits = np.concatenate(
        [np.array(PREAMBLE_SYNC_BITS, dtype=np.uint8), body_bits]
    )

    freq = np.repeat(np.where(bits == 1, f_hi, f_lo), spb)
    phase = 2 * np.pi * np.cumsum(freq) / FS  # continuous phase -> no clicks
    signal = np.sin(phase)

    fade = int(FS * _FADE_MS / 1000)
    if fade > 0 and 2 * fade < len(signal):
        ramp = np.linspace(0.0, 1.0, fade)
        signal[:fade] *= ramp
        signal[-fade:] *= ramp[::-1]

    signal *= _PEAK
    lead = np.zeros(int(FS * _LEAD_S))
    tail = np.zeros(int(FS * _TAIL_S))
    return np.concatenate([lead, signal, tail]).astype(np.float32)


# --------------------------------------------------------------------------- #
# Noise helpers                                                               #
# --------------------------------------------------------------------------- #
def _normalize(sig: np.ndarray, peak: float = 0.7) -> np.ndarray:
    m = float(np.max(np.abs(sig))) if len(sig) else 0.0
    if m > 0:
        sig = sig * (peak / m)
    return sig.astype(np.float32)


def white_noise(seconds: float, rng: np.random.Generator, level: float = 0.2) -> np.ndarray:
    return (rng.normal(0.0, level, int(FS * seconds))).astype(np.float32)


def pink_noise(seconds: float, rng: np.random.Generator, level: float = 0.3) -> np.ndarray:
    """Approximate 1/f noise by shaping white noise in the frequency domain --
    a reasonable stand-in for steady room/HVAC background."""
    n = int(FS * seconds)
    white = rng.normal(0.0, 1.0, n)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, 1.0 / FS)
    scale = np.ones_like(freqs)
    nz = freqs > 0
    scale[nz] = 1.0 / np.sqrt(freqs[nz])
    shaped = np.fft.irfft(spectrum * scale, n=n)
    return _normalize(shaped, level)


def add_noise_at_snr(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise so the active (non-silent) part sits at `snr_db`."""
    active = signal[np.abs(signal) > 1e-6]
    if len(active) == 0:
        return signal.copy()
    sig_rms = float(np.sqrt(np.mean(active.astype(np.float64) ** 2)))
    noise_std = sig_rms / (10 ** (snr_db / 20))
    noise = rng.normal(0.0, noise_std, size=len(signal))
    return (signal + noise).astype(np.float32)


# --------------------------------------------------------------------------- #
# Negatives                                                                   #
# --------------------------------------------------------------------------- #
def room_noise(seconds: float, rng: np.random.Generator) -> np.ndarray:
    """Steady pink background plus a few broadband clicks (door, keyboard)."""
    sig = pink_noise(seconds, rng, level=0.25)
    n = len(sig)
    for _ in range(rng.integers(2, 6)):
        start = int(rng.integers(0, max(1, n - 200)))
        sig[start : start + 100] += rng.normal(0.0, 0.5, 100).astype(np.float32)
    return _normalize(sig, 0.5)


def speech_like(seconds: float, rng: np.random.Generator) -> np.ndarray:
    """Voiced speech stand-in: a wandering fundamental with a few harmonics,
    amplitude-modulated at a syllable rate, plus breath noise. Broadband and
    time-varying -- it must NOT trip a covert-FSK detector."""
    n = int(FS * seconds)
    t = np.arange(n) / FS
    f0 = 120 + 40 * np.sin(2 * np.pi * 0.7 * t + rng.uniform(0, 6.28))
    f0 += rng.normal(0, 5, n).cumsum() * 0.0  # keep stable; placeholder for jitter
    phase = 2 * np.pi * np.cumsum(f0) / FS
    sig = np.zeros(n)
    for k, amp in enumerate((1.0, 0.6, 0.4, 0.25, 0.15), start=1):
        sig += amp * np.sin(k * phase)
    syllable = 0.5 * (1 + np.sin(2 * np.pi * 4.0 * t)) ** 2
    sig *= syllable
    sig += rng.normal(0, 0.05, n)  # breath/broadband
    # Random pauses between "words".
    for _ in range(rng.integers(2, 5)):
        start = int(rng.integers(0, max(1, n - FS // 4)))
        sig[start : start + FS // 5] *= 0.05
    return _normalize(sig, 0.6)


def music_like(seconds: float, rng: np.random.Generator) -> np.ndarray:
    """HARD negative: a chord progression with vibrato. Sustained harmonic
    peaks look narrowband, so this is the strongest test of the detector's
    ability to tell a musical tone from a covert carrier (no preamble, many
    simultaneous notes, no two-tone switching at symbol rate)."""
    n = int(FS * seconds)
    t = np.arange(n) / FS
    scale = np.array([261.6, 293.7, 329.6, 349.2, 392.0, 440.0, 493.9])  # C major
    sig = np.zeros(n)
    note_len = int(FS * 0.5)
    for start in range(0, n, note_len):
        end = min(start + note_len, n)
        seg_t = t[start:end]
        chord = rng.choice(scale, size=3, replace=False)
        vibrato = 1 + 0.01 * np.sin(2 * np.pi * 5.0 * seg_t)
        env = np.minimum(1.0, (seg_t - seg_t[0]) * 20) * np.exp(
            -(seg_t - seg_t[0]) * 0.8
        )
        for root in chord:
            for k, amp in enumerate((1.0, 0.5, 0.3), start=1):
                sig[start:end] += amp * env * np.sin(
                    2 * np.pi * root * k * seg_t * vibrato
                )
    sig += rng.normal(0, 0.02, n)
    return _normalize(sig, 0.6)


NEGATIVE_KINDS = {
    "room": room_noise,
    "speech": speech_like,
    "music": music_like,
    "white": lambda s, rng: _normalize(white_noise(s, rng, 0.3), 0.5),
}


def make_negative(kind: str, seconds: float, rng: np.random.Generator) -> np.ndarray:
    if kind not in NEGATIVE_KINDS:
        raise KeyError(f"unknown negative kind {kind!r}: {sorted(NEGATIVE_KINDS)}")
    return NEGATIVE_KINDS[kind](seconds, rng)
