#!/usr/bin/env python3
"""
corpus.py -- Role 4 (Brett): build the labeled detection corpus.

The plan asks Role 4 to assemble "a labeled set of recordings (real
transmissions at various settings, plus room-noise/speech/music negatives) to
score the detector against." This builds exactly that and writes a manifest that
false_positives.py and results_table.py read.

Positives:
  * v1-audible is rendered by the REAL transmitter (modem.modulate) so the
    corpus contains genuine system output, not an imitation of it.
  * The faster and near-ultrasonic profiles are rendered by synth.fsk_modulate,
    because Role 2's modem does not implement them yet. They are clearly marked
    source=synth in the manifest; swap them for real recordings once V2 lands.
  * Each positive is emitted clean and at several SNRs (simulating distance /
    room noise), so the detector's robustness is measurable.

Negatives:
  * By default, synthesized room / speech / music / white-noise clips, so this
    runs with no external audio.
  * For the real report, pass --negatives-from FOLDER with genuine recordings
    (mono 48 kHz 16-bit WAV); those are used in preference and labeled by
    sub-folder name (e.g. negatives/speech/*.wav -> kind "speech").

Nothing here is secret, but recordings can contain room audio, so the output
folder is git-ignored (*.wav); the manifest is safe to commit.

Usage
-----
    python detection_eval/corpus.py --out detection_eval/corpus
    python detection_eval/corpus.py --out detection_eval/corpus \
        --negatives-from my_recordings/negatives
"""

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import modem  # noqa: E402  (real transmitter)
from framing import frame  # noqa: E402

import bands  # noqa: E402
import synth  # noqa: E402
from detector import load_mono_48k  # noqa: E402

MANIFEST_FIELDS = [
    "path", "label", "kind", "profile", "band",
    "symbol_ms", "body_bytes", "snr_db", "source",
]

# Default experiment grid.
POSITIVE_PROFILES = ["v1-audible", "audible-fast", "near-ultrasonic", "near-ultrasonic-fast"]
POSITIVE_SNRS_DB = [None, 20, 10, 5]     # None = clean
POSITIVE_BODY_BYTES = [64, 256]
NEGATIVE_KINDS = ["room", "speech", "music", "white"]
NEGATIVE_PER_KIND = 3
NEGATIVE_SECONDS = 5.0


def _render_positive(profile: bands.Profile, body: bytes) -> np.ndarray:
    """Real transmitter for the live v1 profile, synth for the rest."""
    if profile.name == "v1-audible":
        return modem.modulate(frame(body))
    return synth.fsk_modulate(frame(body), profile)


def build_positives(out_dir, rng, profiles, snrs, body_sizes):
    rows = []
    for pname in profiles:
        profile = bands.get_profile(pname)
        for nbytes in body_sizes:
            body = rng.bytes(nbytes)
            clean = _render_positive(profile, body)
            for snr in snrs:
                sig = clean if snr is None else synth.add_noise_at_snr(clean, snr, rng)
                snr_tag = "clean" if snr is None else f"{snr}dB"
                fname = f"pos_{pname}_{nbytes}B_{snr_tag}.wav"
                path = os.path.join(out_dir, fname)
                modem.write_wav(path, sig)
                rows.append({
                    "path": path, "label": "positive", "kind": "transmission",
                    "profile": pname, "band": profile.band_label,
                    "symbol_ms": round(profile.symbol_seconds * 1000, 3),
                    "body_bytes": nbytes,
                    "snr_db": "" if snr is None else snr,
                    "source": "real" if pname == "v1-audible" else "synth",
                })
    return rows


def build_synth_negatives(out_dir, rng, kinds, per_kind, seconds):
    rows = []
    for kind in kinds:
        for i in range(per_kind):
            sig = synth.make_negative(kind, seconds, rng)
            path = os.path.join(out_dir, f"neg_{kind}_{i}.wav")
            modem.write_wav(path, sig)
            rows.append({
                "path": path, "label": "negative", "kind": kind,
                "profile": "", "band": "", "symbol_ms": "", "body_bytes": "",
                "snr_db": "", "source": "synth",
            })
    return rows


def import_real_negatives(out_dir, source_dir):
    """Load genuine negative recordings, re-emit them into the corpus folder, and
    label each by its immediate sub-folder name."""
    rows = []
    wavs = sorted(glob.glob(os.path.join(source_dir, "**", "*.wav"), recursive=True))
    if not wavs:
        print(f"[warn] no WAVs under {source_dir}", file=sys.stderr)
    for i, src in enumerate(wavs):
        kind = os.path.basename(os.path.dirname(src)) or "recorded"
        try:
            sig = load_mono_48k(src)
        except (OSError, ValueError) as exc:
            print(f"[skip] {src}: {exc}", file=sys.stderr)
            continue
        path = os.path.join(out_dir, f"neg_{kind}_{i}_{os.path.basename(src)}")
        modem.write_wav(path, sig)
        rows.append({
            "path": path, "label": "negative", "kind": kind,
            "profile": "", "band": "", "symbol_ms": "", "body_bytes": "",
            "snr_db": "", "source": "recorded",
        })
    return rows


def write_manifest(out_dir, rows):
    csv_path = os.path.join(out_dir, "manifest.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)
    json_path = os.path.join(out_dir, "manifest.json")
    with open(json_path, "w") as fh:
        json.dump(rows, fh, indent=2)
    return csv_path, json_path


def load_manifest(out_dir):
    with open(os.path.join(out_dir, "manifest.json")) as fh:
        return json.load(fh)


def build(out_dir, seed=2026, negatives_from=None,
          profiles=POSITIVE_PROFILES, snrs=POSITIVE_SNRS_DB,
          body_sizes=POSITIVE_BODY_BYTES, negative_kinds=NEGATIVE_KINDS,
          negative_per_kind=NEGATIVE_PER_KIND, negative_seconds=NEGATIVE_SECONDS):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = build_positives(out_dir, rng, profiles, snrs, body_sizes)
    if negatives_from:
        rows += import_real_negatives(out_dir, negatives_from)
    else:
        rows += build_synth_negatives(
            out_dir, rng, negative_kinds, negative_per_kind, negative_seconds
        )
    write_manifest(out_dir, rows)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(_HERE, "corpus"),
                    help="output folder (default: detection_eval/corpus)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--negatives-from", metavar="FOLDER",
                    help="use real negative recordings from this folder instead of synth")
    args = ap.parse_args(argv)

    rows = build(args.out, seed=args.seed, negatives_from=args.negatives_from)
    pos = sum(1 for r in rows if r["label"] == "positive")
    neg = len(rows) - pos
    print(f"Wrote {len(rows)} clips to {args.out}  ({pos} positive, {neg} negative)")
    print(f"Manifest: {os.path.join(args.out, 'manifest.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
