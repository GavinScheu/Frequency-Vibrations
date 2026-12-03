"""
detector.py -- Role 4 (Brett): the upgraded covert-channel detector.

V1's "detector" only recognized one hard-coded tone pattern (the 2000/3000 Hz
preamble it was built to decode). The V2 plan asks Role 4 to recognize the
*general signature* of this class of channel on arbitrary input audio, without
the key and without decoding anything:

  1. sustained narrowband energy  -- a carrier that concentrates its power in a
     very narrow frequency region and holds it, unlike speech/music/noise;
  2. FSK-like tone switching       -- the dominant frequency hopping between a
     small, fixed set of tones at symbol-rate dwell times;
  3. near-ultrasonic activity      -- sustained narrowband energy up in the
     ~17-23 kHz band, where normal room audio has essentially nothing.

The detector is deliberately CONTENT-BLIND: it never sees the key, never
decrypts, and keys only on PHY structure. That is the point of a blue-team
detector -- it must catch an encrypted channel, in any band, that it cannot read.

It produces component scores in [0, 1] and one aggregate `score` in [0, 1], so
false_positives.py can sweep a single decision threshold to build an ROC curve.
Booleans at the configured thresholds are reported too, for an explainable
verdict ("which signatures fired").

Dependencies: numpy only. Operates on a mono float array at common.SAMPLE_RATE.
"""

import os
import sys
from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import SAMPLE_RATE  # noqa: E402
from bands import NEAR_ULTRASONIC_HIGH_HZ, NEAR_ULTRASONIC_LOW_HZ  # noqa: E402

FS = SAMPLE_RATE


# --------------------------------------------------------------------------- #
# Configuration                                                               #
# --------------------------------------------------------------------------- #
@dataclass
class DetectorConfig:
    # STFT. nfft=1024 (~21 ms) gives good frequency concentration for the
    # narrowband and ultrasonic tests; hop=256 (~5 ms) resolves symbol-rate
    # switching down to ~10 ms symbols. For much faster symbols, shrink nfft.
    nfft: int = 1024
    hop: int = 256
    min_analysis_hz: float = 200.0      # ignore DC/mains hum below this

    # Active-frame gate: a frame counts as "active" if its band energy is within
    # active_floor_db of the loudest frame. Relative-to-peak is robust whether a
    # clip is mostly silence or mostly signal (a fixed noise percentile is not).
    active_floor_db: float = 20.0       # frames quieter than peak-20 dB are idle

    # Narrowband: a frame is narrowband if this fraction of its spectral power
    # sits in the +/- peak_halfwidth_bins around its single strongest peak.
    peak_halfwidth_bins: int = 2
    peak_concentration_min: float = 0.5
    sustain_target_s: float = 0.15      # a run this long scores narrowband = 1

    # Switching: dominant tones within tone_tol_hz are one cluster; a valid FSK
    # alphabet has 2..max_tones significant clusters, and covert dwell times are
    # short (<= max_symbol_seconds). min_transitions_full transitions -> score 1.
    tone_tol_hz: float = 180.0
    min_cluster_frames: int = 2
    max_tones: int = 8
    max_symbol_seconds: float = 0.060
    min_transitions_full: int = 8

    # Decision thresholds (for the explainable booleans and the default verdict).
    narrowband_min: float = 0.5
    switching_min: float = 0.4
    ultrasonic_min: float = 0.5
    score_threshold: float = 0.5


@dataclass
class DetectionResult:
    detected: bool
    score: float                        # aggregate, [0, 1]
    narrowband_score: float
    switching_score: float
    ultrasonic_score: float
    narrowband_detected: bool
    switching_detected: bool
    ultrasonic_detected: bool
    tones_hz: list = field(default_factory=list)   # significant tone clusters
    active_seconds: float = 0.0
    active_span: tuple = (0.0, 0.0)     # (start_s, end_s) of activity
    reasons: list = field(default_factory=list)

    def one_line(self, name: str = "") -> str:
        tag = "DETECTED" if self.detected else "clear   "
        tones = ",".join(f"{t:.0f}" for t in self.tones_hz) or "-"
        head = f"[{tag}] score={self.score:.2f}"
        parts = (
            f"nb={self.narrowband_score:.2f} sw={self.switching_score:.2f} "
            f"us={self.ultrasonic_score:.2f} tones={tones}Hz"
        )
        why = ("; " + ", ".join(self.reasons)) if self.reasons else ""
        prefix = f"{name}: " if name else ""
        return f"{prefix}{head}  {parts}{why}"


# --------------------------------------------------------------------------- #
# STFT + per-frame features                                                   #
# --------------------------------------------------------------------------- #
def _stft_power(x: np.ndarray, cfg: DetectorConfig):
    """Return (freqs, times, power[frames, bins]) using a Hann-windowed STFT."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("detector expects a mono (1-D) signal")
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x)
    if len(x) < cfg.nfft:
        x = np.pad(x, (0, cfg.nfft - len(x)))

    win = np.hanning(cfg.nfft)
    frames = sliding_window_view(x, cfg.nfft)[:: cfg.hop]
    spec = np.fft.rfft(frames * win, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2)
    freqs = np.fft.rfftfreq(cfg.nfft, 1.0 / FS)
    times = (np.arange(len(frames)) * cfg.hop + cfg.nfft / 2) / FS
    return freqs, times, power


def _longest_run_seconds(mask: np.ndarray, frame_seconds: float) -> float:
    """Longest run of True in `mask`, converted to seconds."""
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best * frame_seconds


# --------------------------------------------------------------------------- #
# Main entry point                                                            #
# --------------------------------------------------------------------------- #
def detect(samples: np.ndarray, cfg: DetectorConfig = None) -> DetectionResult:
    cfg = cfg or DetectorConfig()
    freqs, times, power = _stft_power(samples, cfg)
    frame_seconds = cfg.hop / FS
    n_frames = power.shape[0]

    analysis = freqs >= cfg.min_analysis_hz
    total_power = power[:, analysis].sum(axis=1) + 1e-12

    # --- active-frame gate (relative to the loudest frame) ----------------- #
    peak = float(total_power.max())
    gate = max(peak * (10 ** (-cfg.active_floor_db / 10.0)), 1e-12)
    active = total_power > gate
    n_active = int(active.sum())

    empty = DetectionResult(
        detected=False, score=0.0, narrowband_score=0.0, switching_score=0.0,
        ultrasonic_score=0.0, narrowband_detected=False, switching_detected=False,
        ultrasonic_detected=False, reasons=["no sustained activity above noise floor"],
    )
    if n_active < 3:
        return empty

    # --- per-frame dominant peak + concentration --------------------------- #
    band_power = power.copy()
    band_power[:, ~analysis] = 0.0
    dom_bin = band_power.argmax(axis=1)
    dom_freq = freqs[dom_bin]

    hw = cfg.peak_halfwidth_bins
    peak_conc = np.zeros(n_frames)
    for i in range(n_frames):
        lo = max(0, dom_bin[i] - hw)
        hi = min(power.shape[1], dom_bin[i] + hw + 1)
        peak_conc[i] = band_power[i, lo:hi].sum() / total_power[i]

    narrowband = active & (peak_conc >= cfg.peak_concentration_min)

    # --- signature 1: sustained narrowband energy -------------------------- #
    nb_run_s = _longest_run_seconds(narrowband, frame_seconds)
    nb_coverage = narrowband.sum() / max(1, n_active)
    narrowband_score = min(1.0, nb_run_s / cfg.sustain_target_s) * min(
        1.0, nb_coverage / 0.3
    )

    # --- cluster the narrowband dominant tones ----------------------------- #
    nb_idx = np.where(narrowband)[0]
    nb_freqs = dom_freq[nb_idx]
    clusters = _cluster_tones(nb_freqs, cfg.tone_tol_hz)
    significant = [c for c in clusters if c["count"] >= cfg.min_cluster_frames]
    significant.sort(key=lambda c: c["count"], reverse=True)
    tones_hz = [round(c["center"], 1) for c in significant[: cfg.max_tones]]

    # --- signature 2: FSK-like switching ----------------------------------- #
    switching_score, dwell_s, n_transitions = _switching_score(
        nb_idx, nb_freqs, significant, frame_seconds, cfg
    )
    valid_alphabet = 2 <= len(significant) <= cfg.max_tones
    symbol_like = 0 < dwell_s <= cfg.max_symbol_seconds

    # --- signature 3: near-ultrasonic sustained narrowband ----------------- #
    us_band = narrowband & (dom_freq >= NEAR_ULTRASONIC_LOW_HZ) & (
        dom_freq <= NEAR_ULTRASONIC_HIGH_HZ
    )
    us_run_s = _longest_run_seconds(us_band, frame_seconds)
    ultrasonic_score = min(1.0, us_run_s / cfg.sustain_target_s)

    # --- aggregate --------------------------------------------------------- #
    data_path = float(np.sqrt(max(0.0, narrowband_score) * max(0.0, switching_score)))
    beacon_path = ultrasonic_score  # a held narrowband ultrasonic carrier is itself suspicious
    score = max(data_path, beacon_path)

    narrowband_detected = narrowband_score >= cfg.narrowband_min
    switching_detected = switching_score >= cfg.switching_min
    ultrasonic_detected = ultrasonic_score >= cfg.ultrasonic_min

    reasons = []
    if narrowband_detected:
        reasons.append(f"sustained narrowband energy ({nb_run_s*1000:.0f} ms run)")
    if switching_detected:
        reasons.append(
            f"FSK-like switching ({len(significant)} tones, {n_transitions} hops, "
            f"~{dwell_s*1000:.0f} ms dwell)"
        )
    if ultrasonic_detected:
        reasons.append(f"near-ultrasonic carrier ({us_run_s*1000:.0f} ms run)")
    if not reasons:
        reasons.append("no covert signature above thresholds")

    active_times = times[active]
    span = (float(active_times.min()), float(active_times.max()))

    return DetectionResult(
        detected=score >= cfg.score_threshold,
        score=score,
        narrowband_score=narrowband_score,
        switching_score=switching_score,
        ultrasonic_score=ultrasonic_score,
        narrowband_detected=narrowband_detected,
        switching_detected=switching_detected,
        ultrasonic_detected=ultrasonic_detected,
        tones_hz=tones_hz,
        active_seconds=n_active * frame_seconds,
        active_span=span,
        reasons=reasons,
    )


# --------------------------------------------------------------------------- #
# Tone clustering + switching score                                           #
# --------------------------------------------------------------------------- #
def _cluster_tones(freqs: np.ndarray, tol_hz: float):
    """Greedy 1-D clustering of dominant frequencies within tol_hz."""
    if len(freqs) == 0:
        return []
    order = np.sort(freqs)
    clusters = []
    cur = [order[0]]
    for f in order[1:]:
        if f - cur[-1] <= tol_hz:
            cur.append(f)
        else:
            clusters.append(cur)
            cur = [f]
    clusters.append(cur)
    return [{"center": float(np.mean(c)), "count": len(c)} for c in clusters]


def _switching_score(nb_idx, nb_freqs, significant, frame_seconds, cfg):
    """Score symbol-rate hopping among a small, fixed tone set.

    Returns (score, median_dwell_seconds, n_transitions).
    """
    if len(significant) < 2 or len(nb_idx) < 4:
        return 0.0, 0.0, 0

    centers = np.array([c["center"] for c in significant])
    # Label each narrowband frame by its nearest significant tone (or -1 if far).
    labels = np.full(len(nb_freqs), -1, dtype=int)
    for i, f in enumerate(nb_freqs):
        j = int(np.argmin(np.abs(centers - f)))
        if abs(centers[j] - f) <= cfg.tone_tol_hz:
            labels[i] = j

    # Collapse consecutive identical labels into runs (only over contiguous
    # narrowband frames, so a silence gap breaks a run).
    runs = []  # (label, length_in_frames)
    prev_idx = None
    cur_label = None
    cur_len = 0
    for k, fr in enumerate(nb_idx):
        lab = labels[k]
        contiguous = prev_idx is not None and fr == prev_idx + 1
        if lab == cur_label and contiguous:
            cur_len += 1
        else:
            if cur_label is not None and cur_label >= 0:
                runs.append((cur_label, cur_len))
            cur_label, cur_len = lab, 1
        prev_idx = fr
    if cur_label is not None and cur_label >= 0:
        runs.append((cur_label, cur_len))

    labelled_runs = [r for r in runs if r[0] >= 0]
    if len(labelled_runs) < 2:
        return 0.0, 0.0, 0

    # Transitions between DIFFERENT tones.
    seq = [r[0] for r in labelled_runs]
    n_transitions = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
    dwell_s = float(np.median([r[1] for r in labelled_runs])) * frame_seconds

    base = min(1.0, n_transitions / cfg.min_transitions_full)
    valid_alphabet = 2 <= len(significant) <= cfg.max_tones
    symbol_like = 0 < dwell_s <= cfg.max_symbol_seconds
    if not valid_alphabet:
        base *= 0.2
    if not symbol_like:
        base *= 0.25   # slow note changes (music/melody) are strongly penalized
    return base, dwell_s, n_transitions


# --------------------------------------------------------------------------- #
# Convenience: run on a WAV path                                              #
# --------------------------------------------------------------------------- #
def load_mono_48k(path: str) -> np.ndarray:
    """Load a mono 48 kHz 16-bit PCM WAV (downmixing stereo). Clear error on a
    different rate, since the whole project is fixed at common.SAMPLE_RATE."""
    import wave

    with wave.open(path, "rb") as wav:
        rate = wav.getframerate()
        ch = wav.getnchannels()
        width = wav.getsampwidth()
        if width != 2 or wav.getcomptype() != "NONE":
            raise ValueError(f"{path}: expected 16-bit PCM")
        if rate != FS:
            raise ValueError(f"{path}: expected {FS} Hz, got {rate} Hz")
        raw = wav.readframes(wav.getnframes())

    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return data


def detect_file(path: str, cfg: DetectorConfig = None) -> DetectionResult:
    return detect(load_mono_48k(path), cfg)
