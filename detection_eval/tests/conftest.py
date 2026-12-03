"""Put the repo root and the detection_eval folder on sys.path so these tests
can import both the shared V1 modules (common, modem, demod, ...) and the flat
detection_eval modules (detector, synth, bands, ...)."""
import os
import sys

_TESTS = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_TESTS)
_ROOT = os.path.dirname(_PKG)
for _p in (_ROOT, _PKG):
    if _p not in sys.path:
        sys.path.insert(0, _p)

REPO_ROOT = _ROOT
PKG_DIR = _PKG
