"""V2 physical layer: FSK at any negotiated profile, with FEC (Role 2).

    modulate(frame, profile)      frame bytes -> FEC encode -> preamble + sync + FSK
    demodulate(samples, profile)  the reverse, returning corrected frame bytes

Same waveform recipe as V1's modem.modulate (continuous phase, fades, silence
padding, peak level) and the same receiver approach as demod.py (coarse preamble
search on a 1/10-symbol grid, sample-accurate refine, then one DFT bin pair per
symbol), parameterised by tone pair and symbol length. modem.py and demod.py are
left untouched: CLASSIC_PROFILE here produces the exact samples modem.modulate
does, which a test checks.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from common import (
    BASELINE_PROFILE,
    DemodulationError,
    FecLevel,
    FramingError,
    HEADER_BYTES,
    MAX_BODY,
    PhyProfile,
    SAMPLE_RATE,
    SymbolRate,
    TonePair,
)
from framing import parse_header
from modem import PREAMBLE_AND_SYNC, _FADE_MS, _LEAD_SILENCE_S, _PEAK_AMPLITUDE, _TAIL_SILENCE_S
import fec

FS = SAMPLE_RATE
_KNOWN_BITS = np.asarray(PREAMBLE_AND_SYNC, dtype=np.uint8)
_PREAMBLE_SYMBOLS = len(_KNOWN_BITS)


@dataclass(frozen=True)
class _Tones:
    """DFT reference vectors for one tone pair at one symbol length."""

    sps: int
    ref0: np.ndarray
    ref1: np.ndarray

    def energies(self, windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.abs(windows @ self.ref0), np.abs(windows @ self.ref1)


@lru_cache(maxsize=None)
def _tones(tone_pair: TonePair, rate: SymbolRate) -> _Tones:
    profile = PhyProfile(tone_pair, rate, FecLevel.NONE)
    f0, f1 = profile.tones
    n = np.arange(profile.samples_per_symbol)
    return _Tones(
        profile.samples_per_symbol,
        np.exp(-2j * np.pi * f0 * n / FS),
        np.exp(-2j * np.pi * f1 * n / FS),
    )


# --------------------------------------------------------------------------- #
# Transmit                                                                    #
# --------------------------------------------------------------------------- #
def waveform(bits: np.ndarray, profile: PhyProfile) -> np.ndarray:
    """FSK-modulate bits at the profile's tones and rate, with fades, unpadded."""
    f0, f1 = profile.tones
    freq = np.repeat(np.where(np.asarray(bits) == 1, f1, f0), profile.samples_per_symbol)
    signal = np.sin(2 * np.pi * np.cumsum(freq) / FS)  # continuous phase, no clicks

    fade = int(FS * _FADE_MS / 1000)
    if fade > 0 and 2 * fade < len(signal):
        ramp = np.linspace(0.0, 1.0, fade)
        signal[:fade] *= ramp
        signal[-fade:] *= ramp[::-1]
    return signal * _PEAK_AMPLITUDE


def pad(signal: np.ndarray) -> np.ndarray:
    """Add V1's lead and tail silence and return float32 samples."""
    lead = np.zeros(int(FS * _LEAD_SILENCE_S))
    tail = np.zeros(int(FS * _TAIL_SILENCE_S))
    return np.concatenate([lead, signal, tail]).astype(np.float32)


def frame_bits(frame: bytes, profile: PhyProfile) -> np.ndarray:
    """Preamble + sync + the FEC-coded frame, MSB first."""
    coded = fec.encode_frame(frame, profile.fec)
    return np.concatenate([_KNOWN_BITS, np.unpackbits(np.frombuffer(coded, dtype=np.uint8))])


def modulate(frame: bytes, profile: PhyProfile = BASELINE_PROFILE) -> np.ndarray:
    """Frame bytes -> padded float32 samples at ``profile``."""
    return pad(waveform(frame_bits(frame, profile), profile))


def frame_seconds(frame_len: int, profile: PhyProfile) -> float:
    """Air time of one frame's symbols, excluding the silence padding."""
    return (_PREAMBLE_SYMBOLS + 8 * fec.coded_bytes(frame_len, profile.fec)) * profile.symbol_seconds


def max_frame_seconds(profile: PhyProfile) -> float:
    """The longest transmission at ``profile``; the V2 analogue of MAX_FRAME_SECONDS."""
    return frame_seconds(HEADER_BYTES + MAX_BODY, profile)


# --------------------------------------------------------------------------- #
# Receive                                                                     #
# --------------------------------------------------------------------------- #
def as_audio(samples) -> np.ndarray:
    """Validate a recording the way demod.demodulate does; return float64."""
    audio = np.asarray(samples)
    if audio.ndim != 1 or not np.issubdtype(audio.dtype, np.number) or np.iscomplexobj(audio):
        raise DemodulationError("recording must be a one-dimensional audio signal")
    if not np.all(np.isfinite(audio)):
        raise DemodulationError("recording contains non-finite samples")
    return audio.astype(np.float64, copy=False)


def find_preamble(audio: np.ndarray, profile: PhyProfile, start: int = 0, stop: int | None = None) -> int:
    """Sample index of the best preamble + sync match in audio[start:stop]."""
    tones = _tones(profile.tone_pair, profile.rate)
    sps = tones.sps
    segment = audio[max(0, start):stop]
    offset = max(0, start)
    step = max(1, sps // 10)
    needed = _PREAMBLE_SYMBOLS * sps
    if len(segment) < needed:
        raise DemodulationError("recording ended before the preamble")

    last_start = len(segment) - needed
    grid = sliding_window_view(segment, sps)[::step]
    grid_bits = np.empty(len(grid), dtype=bool)
    for lo in range(0, len(grid), 2048):
        e0, e1 = tones.energies(grid[lo:lo + 2048])
        grid_bits[lo:lo + 2048] = e1 > e0

    offsets = np.rint(np.arange(_PREAMBLE_SYMBOLS) * sps / step).astype(np.intp)
    candidates = np.arange(last_start // step + 1)[:, None] + offsets
    coarse = int(np.argmax(np.count_nonzero(grid_bits[candidates] == _KNOWN_BITS, axis=1))) * step

    # Every grid point within about a third of a symbol of the true start still
    # matches all 24 bits, and argmax takes the earliest. demod.py refines only
    # +-1 step from there, which leaves it locked up to ~30% of a symbol early
    # (bits still decode, but every window straddles two symbols). Refining over
    # +-half a symbol by confidence lands on the true start.
    reach = sps // 2 + step
    starts = np.arange(max(0, coarse - reach), min(last_start, coarse + reach) + 1, dtype=np.intp)
    matches = np.zeros(len(starts), dtype=np.intp)
    confidence = np.zeros(len(starts))
    windows_all = sliding_window_view(segment, sps)
    for symbol, expected in enumerate(_KNOWN_BITS):
        e0, e1 = tones.energies(windows_all[starts + symbol * sps])
        matches += (e1 > e0) == expected
        confidence += np.where(expected, e1 - e0, e0 - e1)

    best = int(np.lexsort((confidence, matches))[-1])
    if matches[best] < _PREAMBLE_SYMBOLS - 2:
        raise DemodulationError("no valid preamble found")
    return offset + int(starts[best])


def symbol_energies(audio: np.ndarray, start: int, count: int, profile: PhyProfile):
    """(energy at bit-0 tone, energy at bit-1 tone) for ``count`` symbols."""
    tones = _tones(profile.tone_pair, profile.rate)
    end = start + count * tones.sps
    if start < 0 or end > len(audio):
        raise DemodulationError("recording ended before the frame was complete")
    return tones.energies(sliding_window_view(audio[start:end], tones.sps)[::tones.sps])


def _read_bytes(audio: np.ndarray, start: int, count: int, profile: PhyProfile) -> bytes:
    e0, e1 = symbol_energies(audio, start, count * 8, profile)
    return np.packbits((e1 > e0).astype(np.uint8)).tobytes()


@dataclass(frozen=True)
class Reception:
    frame: bytes        # header + body, FEC-corrected
    end: int            # sample index just past the frame's last symbol
    corrected: int      # bytes Reed-Solomon repaired (always 0 for FecLevel.NONE)


def receive(samples, profile: PhyProfile = BASELINE_PROFILE, *, start: int = 0) -> Reception:
    """Find, demodulate and FEC-decode the first frame at or after ``start``.

    Raises DemodulationError (no preamble / recording too short), FecError
    (uncorrectable) or FramingError (bad header after correction).
    """
    audio = as_audio(samples)
    sps = profile.samples_per_symbol
    pos = find_preamble(audio, profile, start) + _PREAMBLE_SYMBOLS * sps

    h = fec.header_coded_bytes(profile.fec)
    header, fixed_h = fec.decode_header(_read_bytes(audio, pos, h, profile), profile.fec)
    length = parse_header(header)
    pos += h * 8 * sps

    n = fec.body_coded_bytes(length, profile.fec)
    body, fixed_b = fec.decode_body(_read_bytes(audio, pos, n, profile), length, profile.fec)
    return Reception(header + body, pos + n * 8 * sps, fixed_h + fixed_b)


def demodulate(samples, profile: PhyProfile = BASELINE_PROFILE) -> bytes:
    """Recording -> corrected frame bytes (header + body) at ``profile``."""
    return receive(samples, profile).frame


def demodulate_any(samples, profiles) -> tuple[bytes, PhyProfile]:
    """Try each profile in order; return the first frame that decodes and the
    profile it decoded at. Lets a responder that just switched profiles still
    hear a peer that missed the probe reply and stayed at the baseline."""
    error = DemodulationError("no profiles given")
    for profile in profiles:
        try:
            return demodulate(samples, profile), profile
        except (DemodulationError, FramingError) as e:  # FecError is a FramingError
            error = e
    raise error


# --------------------------------------------------------------------------- #
# Names for CLIs and logs: "classic", "baseline", or tone-rate-fec            #
# (e.g. "ultrasonic-fast-light")                                              #
# --------------------------------------------------------------------------- #
_TONE_NAMES = {TonePair.AUDIBLE: "audible", TonePair.NEAR_ULTRASONIC: "ultrasonic"}


def profile_name(profile: PhyProfile) -> str:
    return f"{_TONE_NAMES[profile.tone_pair]}-{profile.rate.name.lower()}-{profile.fec.name.lower()}"


def parse_profile(name: str) -> PhyProfile:
    """Inverse of profile_name, plus the aliases "classic" and "baseline"."""
    from common import CLASSIC_PROFILE

    aliases = {"classic": CLASSIC_PROFILE, "baseline": BASELINE_PROFILE}
    if name in aliases:
        return aliases[name]
    for t, r, f in ((t, r, f) for t in TonePair for r in SymbolRate for f in FecLevel):
        p = PhyProfile(t, r, f)
        if profile_name(p) == name:
            return p
    raise ValueError(f"unknown PHY profile {name!r} (e.g. classic, baseline, ultrasonic-fast-light)")
