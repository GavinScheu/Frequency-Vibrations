"""Tests for false_positives.py -- scoring, confusion, ROC/AUC."""
import corpus as C
import false_positives as FP


def _small_corpus(tmp_path):
    out = str(tmp_path / "corpus")
    C.build(out, seed=1,
            profiles=["v1-audible", "near-ultrasonic"],
            snrs=[None, 10],
            body_sizes=[64],
            negative_kinds=["room", "speech", "music"],
            negative_per_kind=2,
            negative_seconds=2.0)
    return out


def test_perfect_separation(tmp_path):
    report = FP.analyze(_small_corpus(tmp_path))
    c = report["confusion"]
    assert c["fp"] == 0
    assert c["detection_rate"] == 1.0
    assert c["false_positive_rate"] == 0.0
    assert report["roc_auc"] == 1.0  # Mann-Whitney AUC with clean separation


def test_auc_handles_ties():
    # All negatives score 0, positives score 1 -> AUC must be exactly 1.0.
    assert FP._auc([1.0, 1.0], [0.0, 0.0, 0.0]) == 1.0
    # Completely overlapping identical scores -> 0.5.
    assert FP._auc([0.5], [0.5]) == 0.5


def test_breakdowns_present(tmp_path):
    report = FP.analyze(_small_corpus(tmp_path))
    assert set(report["detection_by_band"]) == {"audible", "near-ultrasonic"}
    assert "music" in report["false_positive_by_kind"]
    # Report formats without error.
    text = FP.format_report(report)
    assert "Detection rate" in text and "False-positive rate" in text
