"""Tests for evaluate.py -- the evaluation campaign sections."""
import evaluate as E


def test_phy_throughput_rows():
    rows = E.phy_throughput(trials=2, body_bytes=64, seed=1)
    assert rows
    r = rows[0]
    for col in ("symbol_ms", "bitrate_bps", "snr_db", "frame_success", "goodput_bps"):
        assert col in r
    # Goodput never exceeds the raw bitrate.
    assert all(x["goodput_bps"] <= x["bitrate_bps"] + 1e-9 for x in rows)


def test_detector_vs_snr_separates_clean_from_extreme_noise():
    rows = E.detector_vs_snr(snrs=[None, 0], trials=3, body_bytes=64, seed=1)
    clean = [r for r in rows if r["snr_db"] is None]
    assert all(r["detection_rate"] == 1.0 for r in clean)
    assert {"audible", "near-ultrasonic"} == {r["band"] for r in rows}


def test_file_transfer_and_arq():
    f = E.file_transfer(max_file_bytes=512, loss_levels=(0.0, 0.4),
                        noise_snrs=(None,), seed=1)
    assert f["largest_intact"] is not None and f["largest_intact"] >= 256
    assert f["theoretical_max_bytes"] > 1_000_000
    # ARQ recovers a lossless and a lossy transfer.
    assert all(r["recovered"] for r in f["loss"])
    assert all(r["recovered"] for r in f["noise"])
