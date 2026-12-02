"""V2 transport tests: fragmentation, reassembly, selective-repeat ARQ (Jacob).

The six the plan requires are grouped at the top; unit tests for the pieces
follow. The ARQ/reassembly tests act on frame *bytes* through a simulated lossy
channel, so they are deterministic and need no audio hardware; tests 1 and 5 go
through the real modem/demod (WAV loopback) for fidelity.
"""

import itertools
import os

import numpy as np
import pytest

from common import (
    ARQ_MAX_ROUNDS,
    DecryptionError,
    FRAGMENT_PAYLOAD_BYTES,
    FrameType,
    MAX_FRAGMENTS,
    ReassemblyError,
    TransportError,
)
from modem import modulate, read_wav, write_wav
from demod import demodulate
import transport as t

KEY = os.urandom(32)


# --------------------------------------------------------------------------- #
# Channels: callables of list[frame_bytes] -> list[frame_bytes]                #
# --------------------------------------------------------------------------- #
def lossless(frames):
    return list(frames)


def wav_channel(tmp_path):
    """A faithful carrier: each frame is modulated, written to a WAV, read back
    and demodulated, exactly as an over-the-air fragment would be."""
    counter = itertools.count()

    def carry(frames):
        heard = []
        for f in frames:
            path = str(tmp_path / f"tx{next(counter)}.wav")
            write_wav(path, modulate(f))
            heard.append(demodulate(read_wav(path)))
        return heard

    return carry


def drop_once(indices, key=KEY):
    """Drop the given fragment indices on the first burst only."""
    fired = {"done": False}

    def carry(frames):
        if fired["done"]:
            return list(frames)
        fired["done"] = True
        kept = [f for f in frames if t.parse_fragment(f, key).index not in indices]
        return kept

    return carry


def corrupt_once(index, key=KEY):
    """Flip a bit in one fragment's tag on the first burst (AEAD must reject it)."""
    fired = {"done": False}

    def carry(frames):
        if fired["done"]:
            return list(frames)
        fired["done"] = True
        out = []
        for f in frames:
            if t.parse_fragment(f, key).index == index:
                bad = bytearray(f)
                bad[-1] ^= 0x01  # last byte is inside the GCM tag
                out.append(bytes(bad))
            else:
                out.append(f)
        return out

    return carry


# =========================================================================== #
# The six required tests                                                       #
# =========================================================================== #
def test_1_multifragment_file_roundtrips_over_wav_loopback(tmp_path):
    data = np.random.default_rng(1).bytes(4000)  # ~9 fragments
    assert t.fragment_count(len(data)) > 1
    carry = wav_channel(tmp_path)
    assert t.run_transfer(data, KEY, carry, carry) == data


def test_2_arq_recovers_exactly_the_dropped_fragments():
    data = np.random.default_rng(2).bytes(6000)  # ~13 fragments
    dropped = {1, 4, 9}

    sender = t.ArqSender(data, KEY)
    receiver = t.ArqReceiver(KEY)
    forward = drop_once(dropped)

    # Round 1: deliver all but the dropped set.
    for heard in forward(sender.outbound()):
        receiver.offer(heard)
    assert receiver.reasm.missing() == dropped
    sender.on_reply(receiver.reply())

    # Round 2 resends exactly the missing fragments, not the whole file.
    resent = {t.parse_fragment(f, KEY).index for f in sender.outbound()}
    assert resent == dropped
    for heard in forward(sender.outbound()):
        receiver.offer(heard)
    sender.on_reply(receiver.reply())

    assert sender.done and receiver.complete() and receiver.data() == data


def test_3_out_of_order_delivery_reassembles():
    data = np.random.default_rng(3).bytes(3000)
    _, total, frames = t.fragment_data(data, KEY)
    receiver = t.ArqReceiver(KEY)
    for f in sorted(frames, key=lambda _: np.random.default_rng(99).random()):  # shuffled
        receiver.offer(f)
    # Shuffle deterministically and feed in reverse too, to be sure.
    receiver = t.ArqReceiver(KEY)
    for f in reversed(frames):
        receiver.offer(f)
    assert receiver.complete() and receiver.data() == data


def test_4_duplicate_delivery_reassembles():
    data = np.random.default_rng(4).bytes(3000)
    _, _, frames = t.fragment_data(data, KEY)
    receiver = t.ArqReceiver(KEY)
    for f in frames:
        receiver.offer(f)
        receiver.offer(f)  # every fragment delivered twice
    assert receiver.complete() and receiver.data() == data


def test_5_message_larger_than_v1_limit_transmits(tmp_path):
    # Well beyond v1's 512-byte cap: a ~30 KB blob, over the real modem/demod.
    data = np.random.default_rng(5).bytes(30_000)
    assert len(data) > 512 and t.fragment_count(len(data)) > 60
    carry = wav_channel(tmp_path)
    assert t.run_transfer(data, KEY, carry, carry) == data


def test_6a_corrupted_fragment_is_detected_and_retransmitted():
    data = np.random.default_rng(6).bytes(5000)
    carry = corrupt_once(3)  # fragment 3 is corrupted on the first burst
    assert t.run_transfer(data, KEY, carry, lossless) == data


def test_6b_wrong_key_control_frame_is_rejected():
    other = os.urandom(32)
    ack = t.build_fragment(FrameType.CONTROL_ACK, 123, 0, 1, b"", other)
    sender = t.ArqSender(b"x" * 10, KEY, msg_id=123)
    sender.on_reply(ack)              # forged ACK under the wrong key
    assert not sender.done            # must not be fooled into finishing
    with pytest.raises(DecryptionError):
        t.parse_fragment(ack, KEY)


def test_6c_ack_nak_round_trip():
    data = np.random.default_rng(7).bytes(2000)
    sender = t.ArqSender(data, KEY)
    receiver = t.ArqReceiver(KEY)

    # Deliver only the first fragment, so the receiver must NAK the rest.
    receiver.offer(sender.outbound()[0])
    nak = receiver.reply()
    assert t.parse_fragment(nak, KEY).frame_type == FrameType.CONTROL_NAK
    sender.on_reply(nak)
    assert sender.pending == set(range(1, sender.total))

    # Deliver the rest, so the receiver ACKs and the sender finishes.
    for f in sender.outbound():
        receiver.offer(f)
    ack = receiver.reply()
    assert t.parse_fragment(ack, KEY).frame_type == FrameType.CONTROL_ACK
    sender.on_reply(ack)
    assert sender.done


def test_6d_arq_gives_up_after_max_rounds():
    data = np.random.default_rng(8).bytes(3000)

    def always_drop_fragment_two(frames):
        return [f for f in frames if t.parse_fragment(f, KEY).index != 2]

    with pytest.raises(TransportError, match="did not complete"):
        t.run_transfer(data, KEY, always_drop_fragment_two, lossless)


# =========================================================================== #
# Unit tests for the pieces                                                    #
# =========================================================================== #
@pytest.mark.parametrize("size", [0, 1, FRAGMENT_PAYLOAD_BYTES, FRAGMENT_PAYLOAD_BYTES + 1, 5000])
def test_fragment_count_and_roundtrip(size):
    data = np.random.default_rng(size + 10).bytes(size)
    msg_id, total, frames = t.fragment_data(data, KEY, msg_id=42)
    assert total == t.fragment_count(size) == max(1, -(-size // FRAGMENT_PAYLOAD_BYTES))
    receiver = t.ArqReceiver(KEY)
    for f in frames:
        frag = t.parse_fragment(f, KEY)
        assert frag.frame_type == FrameType.DATA_FRAGMENT
        assert frag.msg_id == 42 and frag.total == total
        receiver.offer(f)
    assert receiver.data() == data


def test_empty_message_is_one_empty_fragment():
    msg_id, total, frames = t.fragment_data(b"", KEY)
    assert total == 1
    receiver = t.ArqReceiver(KEY)
    receiver.offer(frames[0])
    assert receiver.complete() and receiver.data() == b""


def test_reassembler_rejects_conflicting_total():
    r = t.Reassembler()
    r.add(0, b"a", total=3)
    with pytest.raises(ReassemblyError, match="total changed"):
        r.add(1, b"b", total=4)


def test_reassembler_incomplete_raises():
    r = t.Reassembler()
    r.add(0, b"a", total=2)
    assert r.missing() == {1} and not r.complete()
    with pytest.raises(ReassemblyError, match="missing"):
        r.data()


@pytest.mark.parametrize("total", [1, 8, 9, 100, 3768])
def test_bitmap_round_trips(total):
    missing = set(range(0, total, 3))
    bitmap = t.missing_to_bitmap(missing, total)
    assert len(bitmap) == (total + 7) // 8
    assert t.bitmap_to_missing(bitmap, total) == missing


def test_parse_fragment_rejects_tampered_body():
    frame = t.build_fragment(FrameType.DATA_FRAGMENT, 1, 0, 1, b"hello world!", KEY)
    bad = bytearray(frame)
    bad[-1] ^= 0x01
    with pytest.raises(DecryptionError):
        t.parse_fragment(bytes(bad), KEY)


def test_fragment_data_rejects_oversized_message():
    too_big = b"\x00" * (MAX_FRAGMENTS * FRAGMENT_PAYLOAD_BYTES + 1)
    with pytest.raises(ValueError, match="max is"):
        t.fragment_data(too_big, KEY)


def test_full_transfer_over_lossy_reordering_duplicating_channel():
    data = np.random.default_rng(11).bytes(8000)
    rng = np.random.default_rng(12)
    round_no = {"n": 0}

    def nasty(frames):
        round_no["n"] += 1
        out = list(frames)
        if round_no["n"] == 1:
            out = [f for f in out if rng.random() > 0.35]   # ~35% loss
        rng.shuffle(out)                                    # reorder
        if out:
            out.append(out[0])                              # duplicate one
        return out

    assert t.run_transfer(data, KEY, nasty, lossless) == data
