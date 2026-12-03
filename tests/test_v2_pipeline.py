"""V2 integrated WAV-equivalent loopback (milestones M2 and M3), no hardware.

M2: handshake -> negotiate -> fragment -> FEC-encode -> modulate -> demodulate
    -> FEC-decode -> reassemble -> decrypt, for a file larger than v1's 512 bytes.
M3: ARQ recovers dropped fragments while FEC repairs bit errors, together.

tests/test_session.py runs the same protocol with individual messages lost.
"""

import os

import numpy as np

from common import (
    BASELINE_PROFILE,
    DemodulationError,
    FecLevel,
    FramingError,
    MAX_BODY,
    PhyProfile,
    SAMPLE_RATE,
    SymbolRate,
    TonePair,
)
import phy
import session
import transport

PASSWORD = "correct horse battery staple"


def test_m2_full_v2_loopback_for_a_file_larger_than_v1_limit():
    data = np.random.default_rng(7).bytes(3 * MAX_BODY)
    assert transport.fragment_count(len(data)) > 1
    received, s = session.loopback_transfer(data, password=PASSWORD)
    assert received == data
    assert s.profile.tone_pair == TonePair.NEAR_ULTRASONIC and s.profile.rate == SymbolRate.FAST


def test_m3_arq_and_fec_together_on_a_lossy_noisy_channel():
    key = os.urandom(32)
    rng = np.random.default_rng(11)
    profile = BASELINE_PROFILE
    data = rng.bytes(1600)  # 4 fragments
    stats = {"sent": 0, "corrected": 0, "dropped": 0}

    def hostile(frames):
        """Lose every third fragment outright; hit every survivor with a 0.3 s noise burst."""
        heard = []
        for f in frames:
            stats["sent"] += 1
            if stats["sent"] % 3 == 2:
                stats["dropped"] += 1
                continue
            s = phy.modulate(f, profile)
            lo = int(SAMPLE_RATE * 0.5) + rng.integers(2000, len(s) - SAMPLE_RATE * 1.5)
            s[lo:lo + int(0.3 * SAMPLE_RATE)] = rng.normal(0, 1, int(0.3 * SAMPLE_RATE))
            try:
                rec = phy.receive(s, profile)
            except (DemodulationError, FramingError):
                continue
            stats["corrected"] += rec.corrected
            heard.append(rec.frame)
        return heard

    received = transport.run_transfer(data, key, hostile,
                                      lambda frames: transport.through_audio(frames, profile))
    assert received == data
    assert stats["dropped"] > 0, "ARQ was not exercised"
    assert stats["corrected"] > 0, "FEC was not exercised"


def test_transfer_loopback_accepts_a_profile():
    key = os.urandom(32)
    data = os.urandom(1000)
    fast = PhyProfile(TonePair.NEAR_ULTRASONIC, SymbolRate.FAST, FecLevel.LIGHT)
    assert transport.transfer_loopback(data, key, profile=fast, loss=0.3, seed=2) == data
