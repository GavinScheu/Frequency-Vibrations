#!/usr/bin/env python3
"""
detect_cli.py -- Role 4 (Brett): run the covert-channel detector on audio.

The blue-team counterpart to the receiver: point it at any WAV (or a folder of
them) and it reports, per file, whether the covert-channel signature is present,
which of the three signatures fired, and a confidence score -- without the key
and without decoding anything.

Examples
--------
    # One recording
    python detection_eval/detect_cli.py reference.wav

    # A whole folder, as a table, with a chosen decision threshold
    python detection_eval/detect_cli.py recordings/ --table --threshold 0.6

    # Live-ish: watch the default input device for N seconds (needs sounddevice)
    python detection_eval/detect_cli.py --listen 10
"""

import argparse
import glob
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import detector as D  # noqa: E402


def _wavs(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            out.extend(sorted(glob.glob(os.path.join(p, "**", "*.wav"), recursive=True)))
        else:
            out.append(p)
    return out


def _config_from_args(args) -> D.DetectorConfig:
    cfg = D.DetectorConfig()
    if args.threshold is not None:
        cfg.score_threshold = args.threshold
    if args.nfft is not None:
        cfg.nfft = args.nfft
    if args.hop is not None:
        cfg.hop = args.hop
    return cfg


def _print_table(rows):
    print("| File | Verdict | Score | NB | SW | US | Tones (Hz) |")
    print("|---|---|---:|---:|---:|---:|---|")
    for name, r in rows:
        verdict = "DETECTED" if r.detected else "clear"
        tones = ", ".join(f"{t:.0f}" for t in r.tones_hz) or "-"
        print(
            f"| {os.path.basename(name)} | {verdict} | {r.score:.2f} "
            f"| {r.narrowband_score:.2f} | {r.switching_score:.2f} "
            f"| {r.ultrasonic_score:.2f} | {tones} |"
        )


def _listen(seconds: float, cfg: D.DetectorConfig, device=None) -> int:
    try:
        import sounddevice as sd
    except Exception as exc:  # pragma: no cover - hardware/optional dep
        print(f"--listen needs sounddevice: {exc}", file=sys.stderr)
        return 2
    print(f"[capturing {seconds:g}s from the microphone]")
    audio = sd.rec(int(D.FS * seconds), samplerate=D.FS, channels=1,
                   dtype="float32", device=device)
    sd.wait()
    r = D.detect(audio[:, 0], cfg)
    print(r.one_line("microphone"))
    return 0 if not r.detected else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="WAV files or folders to scan")
    ap.add_argument("--table", action="store_true", help="print a Markdown table")
    ap.add_argument("--threshold", type=float, help="decision threshold on the score [0..1]")
    ap.add_argument("--nfft", type=int, help="override STFT window size")
    ap.add_argument("--hop", type=int, help="override STFT hop size")
    ap.add_argument("--listen", type=float, metavar="SECONDS",
                    help="capture from the default microphone instead of reading files")
    ap.add_argument("--device", type=int, default=None, help="input device index for --listen")
    args = ap.parse_args(argv)

    cfg = _config_from_args(args)

    if args.listen:
        return _listen(args.listen, cfg, args.device)

    files = _wavs(args.paths)
    if not files:
        ap.error("give one or more WAV files/folders, or use --listen")

    rows = []
    any_detected = False
    for path in files:
        try:
            r = D.detect_file(path, cfg)
        except (OSError, ValueError) as exc:
            print(f"{path}: skipped ({exc})", file=sys.stderr)
            continue
        rows.append((path, r))
        any_detected = any_detected or r.detected
        if not args.table:
            print(r.one_line(os.path.basename(path)))

    if args.table and rows:
        _print_table(rows)

    return 1 if any_detected else 0


if __name__ == "__main__":
    raise SystemExit(main())
