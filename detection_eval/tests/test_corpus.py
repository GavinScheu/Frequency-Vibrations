"""Tests for corpus.py -- the labeled recording set + manifest."""
import os

import corpus as C


def test_build_small_corpus(tmp_path):
    out = str(tmp_path / "corpus")
    rows = C.build(
        out, seed=1,
        profiles=["v1-audible", "near-ultrasonic"],
        snrs=[None, 10],
        body_sizes=[64],
        negative_kinds=["room", "music"],
        negative_per_kind=2,
        negative_seconds=2.0,
    )
    pos = [r for r in rows if r["label"] == "positive"]
    neg = [r for r in rows if r["label"] == "negative"]
    assert len(pos) == 2 * 2 * 1   # profiles x snrs x bodies
    assert len(neg) == 2 * 2       # kinds x per_kind

    # Every manifest file exists on disk.
    for r in rows:
        assert os.path.exists(r["path"])

    # Manifest round-trips.
    loaded = C.load_manifest(out)
    assert len(loaded) == len(rows)
    assert set(loaded[0]) == set(C.MANIFEST_FIELDS)

    # The real transmitter is used for v1-audible; synth for ultrasonic.
    by_profile = {r["profile"]: r["source"] for r in pos}
    assert by_profile["v1-audible"] == "real"
    assert by_profile["near-ultrasonic"] == "synth"


def test_import_real_negatives(tmp_path):
    """A folder of 'real' negatives is relabeled by sub-folder name."""
    import numpy as np
    import modem
    import synth

    src = tmp_path / "neg" / "speech"
    src.mkdir(parents=True)
    modem.write_wav(str(src / "a.wav"),
                    synth.make_negative("speech", 1.0, np.random.default_rng(0)))

    out = str(tmp_path / "corpus2")
    rows = C.build(out, seed=2, profiles=["v1-audible"], snrs=[None],
                   body_sizes=[64], negatives_from=str(tmp_path / "neg"))
    neg = [r for r in rows if r["label"] == "negative"]
    assert neg and neg[0]["kind"] == "speech"
    assert neg[0]["source"] == "recorded"
