#!/usr/bin/env python3
"""
false_positives.py -- Role 4 (Brett): detector scoring and false-positive rate.

The plan: "Measure the false-positive rate: run the detector against normal room
audio, speech, and music and report how often it misfires, not just how well it
catches real transmissions."

This scores every clip in the corpus once, then reports:
  * detection rate (true-positive rate) on transmissions, broken down by band,
    profile and SNR;
  * false-positive rate on negatives, broken down by kind (room/speech/music);
  * a confusion matrix at the chosen threshold;
  * an ROC sweep over the decision threshold, with AUC, so the detector's
    operating point can be chosen deliberately rather than guessed.

Reads the corpus manifest from corpus.py. Writes a JSON report and prints
Markdown tables. matplotlib is used only if --plot is given (lazy import).

Usage
-----
    python detection_eval/corpus.py --out detection_eval/corpus
    python detection_eval/false_positives.py --corpus detection_eval/corpus
    python detection_eval/false_positives.py --corpus detection_eval/corpus \
        --threshold 0.6 --plot detection_eval/results/roc.png
"""

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import detector as D  # noqa: E402
import corpus as C  # noqa: E402


def score_corpus(corpus_dir, cfg=None):
    """Run the detector on every clip; return a list of per-clip score records."""
    cfg = cfg or D.DetectorConfig()
    rows = C.load_manifest(corpus_dir)
    records = []
    for row in rows:
        try:
            res = D.detect_file(row["path"], cfg)
        except (OSError, ValueError) as exc:
            print(f"[skip] {row['path']}: {exc}", file=sys.stderr)
            continue
        records.append({
            "path": row["path"],
            "label": row["label"],
            "kind": row["kind"],
            "profile": row.get("profile", ""),
            "band": row.get("band", ""),
            "snr_db": row.get("snr_db", ""),
            "score": res.score,
            "narrowband": res.narrowband_score,
            "switching": res.switching_score,
            "ultrasonic": res.ultrasonic_score,
        })
    return records


def _rate(hits, total):
    return (hits / total) if total else float("nan")


def confusion(records, threshold):
    tp = fp = tn = fn = 0
    for r in records:
        pos = r["label"] == "positive"
        fired = r["score"] >= threshold
        if pos and fired:
            tp += 1
        elif pos and not fired:
            fn += 1
        elif not pos and fired:
            fp += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "detection_rate": _rate(tp, tp + fn),
            "false_positive_rate": _rate(fp, fp + tn),
            "precision": _rate(tp, tp + fp) if (tp + fp) else float("nan")}


def _breakdown(records, key, threshold, label):
    groups = {}
    for r in records:
        if r["label"] != label:
            continue
        groups.setdefault(str(r[key]) or "(n/a)", []).append(r)
    out = {}
    for name, rs in sorted(groups.items()):
        hits = sum(1 for r in rs if r["score"] >= threshold)
        out[name] = {"hits": hits, "total": len(rs), "rate": _rate(hits, len(rs))}
    return out


def _auc(pos_scores, neg_scores):
    """ROC AUC via the Mann-Whitney U statistic: the probability a random
    positive outscores a random negative (ties count half). Handles tied scores
    correctly, where a naive trapezoid over the curve does not."""
    if not pos_scores or not neg_scores:
        return float("nan")
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos_scores) * len(neg_scores))


def roc(records, steps=101):
    thresholds = np.linspace(0.0, 1.0, steps)
    pts = []
    for t in thresholds:
        c = confusion(records, t)
        pts.append({"threshold": float(t),
                    "tpr": c["detection_rate"],
                    "fpr": c["false_positive_rate"]})
    pos = [r["score"] for r in records if r["label"] == "positive"]
    neg = [r["score"] for r in records if r["label"] == "negative"]
    return pts, _auc(pos, neg)


def analyze(corpus_dir, threshold=None, cfg=None):
    cfg = cfg or D.DetectorConfig()
    threshold = cfg.score_threshold if threshold is None else threshold
    records = score_corpus(corpus_dir, cfg)
    roc_pts, auc = roc(records)
    return {
        "threshold": threshold,
        "n_clips": len(records),
        "confusion": confusion(records, threshold),
        "detection_by_band": _breakdown(records, "band", threshold, "positive"),
        "detection_by_profile": _breakdown(records, "profile", threshold, "positive"),
        "detection_by_snr": _breakdown(records, "snr_db", threshold, "positive"),
        "false_positive_by_kind": _breakdown(records, "kind", threshold, "negative"),
        "roc_auc": auc,
        "roc": roc_pts,
        "records": records,
    }


# --------------------------------------------------------------------------- #
# Reporting                                                                    #
# --------------------------------------------------------------------------- #
def _fmt_rate(x):
    return "n/a" if x != x else f"{x*100:.1f}%"  # x!=x detects NaN


def _breakdown_table(title, col, data):
    lines = [f"**{title}**", "", f"| {col} | Hits/Total | Rate |", "|---|---:|---:|"]
    for name, d in data.items():
        lines.append(f"| {name} | {d['hits']}/{d['total']} | {_fmt_rate(d['rate'])} |")
    return "\n".join(lines)


def format_report(report) -> str:
    c = report["confusion"]
    out = []
    out.append(f"## Detector evaluation (threshold = {report['threshold']:.2f})")
    out.append("")
    out.append(f"Clips scored: {report['n_clips']}  |  ROC AUC: {report['roc_auc']:.3f}")
    out.append("")
    out.append("**Confusion matrix**")
    out.append("")
    out.append("| | Predicted covert | Predicted clear |")
    out.append("|---|---:|---:|")
    out.append(f"| Actual transmission | TP {c['tp']} | FN {c['fn']} |")
    out.append(f"| Actual normal audio | FP {c['fp']} | TN {c['tn']} |")
    out.append("")
    out.append(f"- Detection rate (TPR): **{_fmt_rate(c['detection_rate'])}**")
    out.append(f"- False-positive rate (FPR): **{_fmt_rate(c['false_positive_rate'])}**")
    out.append(f"- Precision: {_fmt_rate(c['precision'])}")
    out.append("")
    out.append(_breakdown_table("Detection rate by band", "Band", report["detection_by_band"]))
    out.append("")
    out.append(_breakdown_table("Detection rate by SNR", "SNR", report["detection_by_snr"]))
    out.append("")
    out.append(_breakdown_table("False positives by audio kind", "Kind",
                                report["false_positive_by_kind"]))
    return "\n".join(out)


def plot_roc(report, path):  # pragma: no cover - plotting
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fpr = [p["fpr"] for p in report["roc"]]
    tpr = [p["tpr"] for p in report["roc"]]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, marker=".", label=f"AUC = {report['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("Detection rate (TPR)")
    ax.set_title("Covert-channel detector ROC")
    ax.legend(loc="lower right")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default=os.path.join(_HERE, "corpus"),
                    help="corpus folder built by corpus.py")
    ap.add_argument("--threshold", type=float, help="decision threshold [0..1]")
    ap.add_argument("--out", help="write the full JSON report here")
    ap.add_argument("--plot", metavar="PNG", help="save an ROC plot (needs matplotlib)")
    args = ap.parse_args(argv)

    if not os.path.exists(os.path.join(args.corpus, "manifest.json")):
        ap.error(f"no manifest in {args.corpus}; run corpus.py first")

    report = analyze(args.corpus, threshold=args.threshold)
    print(format_report(report))

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump({k: v for k, v in report.items() if k != "records"}, fh, indent=2)
        print(f"\nJSON report: {args.out}")
    if args.plot:
        print(f"ROC plot: {plot_roc(report, args.plot)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
