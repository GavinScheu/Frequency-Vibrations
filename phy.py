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
class Tones:
    """DFT reference vectors for one tone pair at one symbol length."""

    sps: int
    ref0: np.ndarray
    ref1: np.ndarray

    def energies(self, windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.abs(windows @ self.ref0), np.abs(windows @ self.ref1)


def make_tones(f0: float, f1: float, sps: int) -> Tones:
    n = np.arange(sps)
    return Tones(sps, np.exp(-2j * np.pi * f0 * n / FS), np.exp(-2j * np.pi * f1 * n / FS))


@lru_cache(maxsize=None)
def _tones(tone_pair: TonePair, rate: SymbolRate) -> Tones:
    profile = PhyProfile(tone_pair, rate, FecLevel.NONE)
    return make_tones(*profile.tones, profile.samples_per_symbol)


def tones_for(profile: PhyProfile) -> Tones:
    return _tones(profile.tone_pair, profile.rate)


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
    return locate_preamble(audio, _tones(profile.tone_pair, profile.rate), start, stop)


def locate_preamble(audio: np.ndarray, tones: Tones, start: int = 0, stop: int | None = None) -> int:
    """find_preamble for any tone pair and symbol length (demod.py uses this too)."""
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


class SymbolReader:
    """Reads consecutive symbols from ``start``, following clock drift.

    The two machines' sound cards never run at exactly the same rate; 250 ppm
    is normal (measured 263 ppm in the first Mac/Windows test). That moves the
    symbol boundaries 0.12 samples per 480-sample symbol: a quarter of a symbol
    after about 1000 symbols, so a fixed grid fails on anything longer than a
    few seconds. Every BLOCK symbols the reader tries small shifts of its grid
    and keeps the one where the symbols are most clearly one tone or the other
    (largest sum of |e1 - e0|; windows that straddle two symbols score lower).
    A shift is taken only when it beats staying put by MIN_GAIN, so a run of
    identical symbols, which carries no timing information, can't make the grid
    wander on noise.
    """

    BLOCK = 32
    MIN_GAIN = 0.01

    def __init__(self, audio: np.ndarray, start: int, tones: Tones):
        self.audio, self.tones = audio, tones
        self.pos = float(start)
        self.max_shift = max(2, tones.sps // 40)   # covers ~750 ppm per block
        self._windows = sliding_window_view(audio, tones.sps)

    @property
    def position(self) -> int:
        """Sample index just past the last symbol read."""
        return int(round(self.pos))

    def _starts(self, at: float, n: int) -> np.ndarray:
        return np.rint(at + np.arange(n) * self.tones.sps).astype(np.intp)

    def _fits(self, starts: np.ndarray) -> bool:
        return starts[0] >= 0 and starts[-1] < len(self._windows)

    def energies(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        out0, out1 = [], []
        while count > 0:
            n = min(self.BLOCK, count)
            if not self._fits(self._starts(self.pos, n)):
                raise DemodulationError("recording ended before the frame was complete")
            shift = self._best_shift(n)
            self.pos += shift
            e0, e1 = self.tones.energies(self._windows[self._starts(self.pos, n)])
            out0.append(e0)
            out1.append(e1)
            self.pos += n * self.tones.sps
            count -= n
        return np.concatenate(out0), np.concatenate(out1)

    def _best_shift(self, n: int) -> int:
        shifts = [d for d in range(-self.max_shift, self.max_shift + 1)
                  if self._fits(self._starts(self.pos + d, n))]
        starts = np.concatenate([self._starts(self.pos + d, n) for d in shifts])
        e0, e1 = self.tones.energies(self._windows[starts])
        score = np.abs(e1 - e0).reshape(len(shifts), n).sum(axis=1)
        here = score[shifts.index(0)]
        best = int(np.argmax(score))
        return shifts[best] if score[best] > here * (1 + self.MIN_GAIN) else 0

    def read_bytes(self, count: int) -> bytes:
        e0, e1 = self.energies(count * 8)
        return np.packbits((e1 > e0).astype(np.uint8)).tobytes()


@dataclass(frozen=True)
class Reception:
    frame: bytes        # header + body, FEC-corrected
    end: int            # sample index just past the frame's last symbol
    corrected: int      # bytes Reed-Solomon repaired (always 0 for FecLevel.NONE)
    slip: int = 0       # +1: an extra symbol was dropped, -1: a lost one restored


def receive(samples, profile: PhyProfile = BASELINE_PROFILE, *, start: int = 0) -> Reception:
    """Find, demodulate and FEC-decode the first frame at or after ``start``.

    Raises DemodulationError (no preamble / recording too short), FecError
    (uncorrectable) or FramingError (bad header after correction).
    """
    audio = as_audio(samples)
    tones = _tones(profile.tone_pair, profile.rate)
    reader = SymbolReader(audio, locate_preamble(audio, tones, start) + _PREAMBLE_SYMBOLS * tones.sps, tones)

    h = fec.header_coded_bytes(profile.fec)
    header, fixed_h = fec.decode_header(reader.read_bytes(h), profile.fec)
    length = parse_header(header)

    n = fec.body_coded_bytes(length, profile.fec)
    e0, e1 = reader.energies(8 * n)
    bits = (e1 > e0).astype(np.uint8)
    end = reader.position
    try:
        body, fixed_b = fec.decode_body(np.packbits(bits).tobytes(), length, profile.fec)
        return Reception(header + body, end, fixed_h + fixed_b)
    except FramingError:  # FecError
        if profile.fec == FecLevel.NONE:
            raise
    try:
        e0, e1 = reader.energies(8)   # the symbols just past the frame, for a dropped extra one
        bits = np.concatenate([bits, (e1 > e0).astype(np.uint8)])
    except DemodulationError:
        pass
    body, fixed_b, slip = _repair_slip(bits, n, length, profile.fec)
    return Reception(header + body, end + slip * tones.sps, fixed_h + fixed_b, slip)


def _repair_slip(bits: np.ndarray, n: int, length: int, level: FecLevel) -> tuple[bytes, int, int]:
    """Decode a body whose symbol stream gained or lost one whole symbol.

    Live captures on Windows lost or zero-filled single 10 ms audio buffers.
    At the baseline rate that is exactly one symbol, and every tone has whole
    cycles per symbol, so the bits after it stay crisp but shifted by one;
    SymbolReader can't see it and every RS block fails. Re-aligning at each
    byte boundary in turn (dropping one symbol, or restoring a lost one as a
    0) leaves one bad byte, which RS corrects. Boundaries a little before the
    true slip also decode, but by spending RS capacity on the bytes in
    between, so the one needing the fewest corrections wins. A wrong guess
    fails RS; a frame that slipped twice still raises FecError and is resent
    by ARQ. A miscorrection would still fail the AES-GCM tag.
    """
    best, last = None, None
    for j in range(n):
        p = 8 * j
        candidates = [(-1, np.insert(bits, p, 0))]
        if len(bits) > 8 * n:
            candidates.insert(0, (1, np.delete(bits, p)))
        for slip, shifted in candidates:
            try:
                body, fixed = fec.decode_body(np.packbits(shifted[:8 * n]).tobytes(), length, level)
            except FramingError as e:
                last = e
                continue
            if best is None or fixed < best[1]:
                best = (body, fixed, slip)
    if best is None:
        raise last
    return best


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
