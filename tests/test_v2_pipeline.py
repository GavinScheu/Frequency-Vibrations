"""V2 integrated WAV-equivalent loopback (milestones M2 and M3), no hardware.

M2: handshake -> negotiate -> fragment -> FEC-encode -> modulate -> demodulate
    -> FEC-decode -> reassemble -> decrypt, for a file larger than v1's 512 bytes.
M3: ARQ recovers dropped fragments while FEC repairs bit errors, together.

The PAKE messages ride plain baseline frames here as a stand-in: the
CONTROL_HANDSHAKE wire format is Role 1's to define.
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
from crypto import begin_pake, respond_pake
from framing import deframe, frame
import phy
import probe
import transport

PASSWORD = "correct horse battery staple"


def _over_baseline(message: bytes) -> bytes:
    """Stand-in handshake carriage: one PAKE message through the baseline PHY."""
    padded = message + bytes(max(0, 28 - len(message)))  # frame() needs >= MIN_BODY
    heard = deframe(phy.demodulate(phy.modulate(frame(padded), BASELINE_PROFILE)))
    return heard[:len(message)]


def _handshake() -> tuple[bytes, bytes]:
    a = begin_pake(PASSWORD)
    a_message = _over_baseline(a.start())
    b = respond_pake(PASSWORD, a_message)
    a_result = a.finish(_over_baseline(b.start()))
    b_result = b.finish(a_message)
    a.verify_confirmation(_over_baseline(b_result.confirmation))
    b.verify_confirmation(_over_baseline(a_result.confirmation))
    return a_result.session_key, b_result.session_key


def test_m2_full_v2_loopback_for_a_file_larger_than_v1_limit():
    key_a, key_b = _handshake()
    assert key_a == key_b

    agreed, responder = probe.negotiate(key_a, lambda x: x, lambda x: x)
    assert agreed == responder
    assert agreed.tone_pair == TonePair.NEAR_ULTRASONIC and agreed.rate == SymbolRate.FAST

    data = np.random.default_rng(7).bytes(3 * MAX_BODY)
    assert transport.fragment_count(len(data)) > 1
    received = transport.run_transfer(
        data, key_a,
        lambda frames: transport.through_audio(frames, agreed),
        lambda frames: transport.through_audio(frames, agreed),
    )
    assert received == data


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


def test_sendfile_self_test_with_negotiated_phy(tmp_path, capsys):
    import sendfile

    key_path = tmp_path / "key.bin"
    key_path.write_bytes(os.urandom(32))
    key_path.chmod(0o600)
    src, out = tmp_path / "in.bin", tmp_path / "out.bin"
    src.write_bytes(os.urandom(1200))
    rc = sendfile.main([str(src), "--key", str(key_path), "--self-test", str(out),
                        "--phy", "auto", "--loss", "0.3"])
    assert rc == 0
    assert out.read_bytes() == src.read_bytes()
    assert "phy ultrasonic-fast-light" in capsys.readouterr().out


def test_sendfile_rejects_unknown_phy(tmp_path):
    import sendfile

    key_path = tmp_path / "key.bin"
    key_path.write_bytes(os.urandom(32))
    key_path.chmod(0o600)
    assert sendfile.main([str(tmp_path / "x"), "--key", str(key_path), "--phy", "nope"]) == 1
