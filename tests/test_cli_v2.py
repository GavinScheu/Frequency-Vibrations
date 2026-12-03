"""V2 CLI tests: the live code paths of send/receive --password, sendfile/recvfile
and keygen --password, with session.AudioLink swapped for a LoopbackLink pair."""

import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

import keygen
import receive
import recvfile
import send
import sendfile
import session

PASSWORD = "plum-anchor-77"


@pytest.fixture
def linked(monkeypatch):
    """--device 1 is the sender's end, --device 2 the receiver's."""
    a, b = session.LoopbackLink.pair()
    monkeypatch.setattr(session, "AudioLink", lambda device=None, **kw: {1: a, 2: b}[device])
    monkeypatch.setenv(session.PASSWORD_ENV_VAR, PASSWORD)
    return a, b


@pytest.fixture
def key_file(tmp_path):
    p = tmp_path / "key.bin"
    p.write_bytes(os.urandom(32))
    p.chmod(0o600)
    return p


def test_send_and_receive_password_mode(linked, monkeypatch, capsys):
    message = "meet at the north door — 7pm " * 30  # far beyond V1's 484-byte limit
    with ThreadPoolExecutor(max_workers=1) as pool:
        rx = pool.submit(receive.main, ["--password", "--device", "2"])
        monkeypatch.setattr(sys, "argv", ["send.py", message, "--password", "--device", "1"])
        assert send.main() == 0
        assert rx.result() == 0
    assert message.strip() in capsys.readouterr().out


def test_sendfile_and_recvfile_live_paths(linked, tmp_path):
    src, out = tmp_path / "photo.bin", tmp_path / "got.bin"
    src.write_bytes(os.urandom(2500))
    with ThreadPoolExecutor(max_workers=1) as pool:
        rx = pool.submit(recvfile.main, ["--out", str(out), "--password", "--device", "2"])
        assert sendfile.main([str(src), "--password", "--device", "1"]) == 0
        assert rx.result() == 0
    assert out.read_bytes() == src.read_bytes()


def test_wrong_password_is_one_clean_error_line(monkeypatch, tmp_path, capsys):
    a, b = session.LoopbackLink.pair()
    monkeypatch.setattr(session, "AudioLink", lambda device=None, **kw: {1: a, 2: b}[device])
    receiver_thread = "rx"  # the receiver types a different password from the sender
    monkeypatch.setattr(session, "read_password",
                        lambda prompt="": "x" if threading.current_thread().name.startswith(receiver_thread)
                        else PASSWORD)
    src = tmp_path / "f.bin"
    src.write_bytes(b"secret")

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix=receiver_thread) as pool:
        rx = pool.submit(recvfile.main, ["--out", str(tmp_path / "o"), "--password", "--device", "2"])
        assert sendfile.main([str(src), "--password", "--device", "1"]) == 1
        assert rx.result() == 1
    err = capsys.readouterr().err
    assert err.count("handshake failed (wrong password?)") == 2
    assert not (tmp_path / "o").exists()


def test_sendfile_self_test_with_password(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv(session.PASSWORD_ENV_VAR, PASSWORD)
    src, out = tmp_path / "in.bin", tmp_path / "out.bin"
    src.write_bytes(os.urandom(1500))
    assert sendfile.main([str(src), "--password", "--self-test", str(out), "--loss", "0.3"]) == 0
    assert out.read_bytes() == src.read_bytes()
    assert "phy ultrasonic-fast-light" in capsys.readouterr().out


def test_sendfile_self_test_with_key_and_fixed_phy(key_file, tmp_path, capsys):
    src, out = tmp_path / "in.bin", tmp_path / "out.bin"
    src.write_bytes(os.urandom(700))
    assert sendfile.main([str(src), "--key", str(key_file), "--phy", "baseline",
                          "--self-test", str(out)]) == 0
    assert out.read_bytes() == src.read_bytes()
    assert "phy audible-slow-strong" in capsys.readouterr().out


@pytest.mark.parametrize("args", [["--phy", "nope"], ["--key", "/nonexistent/key.bin"]])
def test_sendfile_bad_options(tmp_path, args, capsys):
    src = tmp_path / "in.bin"
    src.write_bytes(b"x")
    assert sendfile.main([str(src), *args, "--self-test", str(tmp_path / "o")]) == 1
    assert capsys.readouterr().err.startswith("error:")


def test_keygen_password_prints_a_password_and_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["keygen.py", "--password"])
    assert keygen.main() == 0
    first = capsys.readouterr().out.splitlines()[0]
    assert re.fullmatch(r"[a-z2-7]{4}(-[a-z2-7]{4}){3}", first)
    assert os.listdir(tmp_path) == []
    assert keygen.make_password() != keygen.make_password()
