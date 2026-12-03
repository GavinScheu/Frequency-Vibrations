"""V2 transport: fragmentation, reassembly, reverse-channel ARQ (Jacob).

Moves arbitrary binary data (files/images, not just short text) across the V1
acoustic link. A message is split into numbered fragments, each its own
self-authenticating AEAD blob riding the unchanged V1 frame/modem stack:

    data bytes
      -> split into chunks <= FRAGMENT_PAYLOAD_BYTES
            each fragment plaintext = TYPE(1) MSG_ID(4) INDEX(2) TOTAL(2) PAYLOAD
      -> aead.encrypt_bytes()   nonce + ciphertext + tag   (per fragment)
      -> framing.frame()        length + CRC + body         (reused, unchanged)
      -> modem.modulate()       preamble + sync + FSK       (reused, unchanged)
         or phy.modulate(profile)  FEC + negotiated tones/rate (V2 PHY, Role 2)

Because every fragment is independently authenticated, a dropped fragment (its
preamble is lost -> DemodulationError) or a corrupted one (its tag fails ->
DecryptionError) is detected *precisely by index*. That is what lets the
receiver acknowledge exactly what it got and the sender resend only what is
missing (selective repeat), rather than retransmitting the whole message.

The ARQ logic (ArqSender / ArqReceiver / run_transfer) works on frame *bytes*
and knows nothing about audio, so it is deterministic and testable without
hardware. Audio is confined to the ``through_audio`` carrier and the CLIs.

Control frames (ACK/NAK) reuse the same envelope: the fragment header already
carries MSG_ID and TOTAL, so an ACK needs no payload and a NAK carries only a
missing-fragment bitmap.
"""

import os
import struct
from dataclasses import dataclass

from common import (
    ARQ_MAX_ROUNDS,
    DecryptionError,
    DemodulationError,
    FRAGMENT_PAYLOAD_BYTES,
    FrameType,
    FramingError,
    MAX_FRAGMENTS,
    MSG_ID_BYTES,
    ReassemblyError,
    TRANSPORT_HEADER_BYTES,
    TURN_GAP_SECONDS,
    TransportError,
)
import aead
import framing

# TYPE(1, unsigned byte) MSG_ID(4) INDEX(2) TOTAL(2), big-endian, no padding = 9 bytes.
_HEADER = struct.Struct(">BIHH")
assert _HEADER.size == TRANSPORT_HEADER_BYTES


# --------------------------------------------------------------------------- #
# One fragment, decoded                                                        #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Fragment:
    frame_type: FrameType
    msg_id: int
    index: int
    total: int
    payload: bytes


# --------------------------------------------------------------------------- #
# Build / parse a single frame                                                 #
# --------------------------------------------------------------------------- #
def build_fragment(frame_type, msg_id, index, total, payload, key) -> bytes:
    """Pack one fragment or control frame into frame bytes ready for modem.modulate.

    Returns header+body (what framing.frame produces); the preamble and sync
    byte are added later by modem.modulate, exactly as in V1.
    """
    header = _HEADER.pack(int(frame_type), msg_id, index, total)
    return framing.frame(aead.encrypt_bytes(header + payload, key))


def parse_fragment(frame_bytes, key) -> Fragment:
    """Reverse build_fragment on the bytes demod.demodulate returns.

    Raises FramingError (bad header), DecryptionError (wrong key / corrupted),
    or TransportError (decrypts but the transport header is malformed).
    """
    plain = aead.decrypt_bytes(framing.deframe(frame_bytes), key)
    if len(plain) < TRANSPORT_HEADER_BYTES:
        raise TransportError("fragment shorter than its transport header")
    raw_type, msg_id, index, total = _HEADER.unpack(plain[:TRANSPORT_HEADER_BYTES])
    try:
        frame_type = FrameType(raw_type)
    except ValueError:
        raise TransportError(f"unknown frame type {raw_type}") from None
    return Fragment(frame_type, msg_id, index, total, plain[TRANSPORT_HEADER_BYTES:])


# --------------------------------------------------------------------------- #
# Fragmentation                                                               #
# --------------------------------------------------------------------------- #
def fragment_count(size: int) -> int:
    """How many fragments ``size`` bytes split into (always at least one)."""
    return max(1, -(-size // FRAGMENT_PAYLOAD_BYTES))  # ceil, min 1 (an empty message)


def fragment_data(data: bytes, key, msg_id: int | None = None):
    """Split ``data`` into DATA_FRAGMENT frame bytes.

    Returns (msg_id, total, frames). A fresh random msg_id is chosen if none is
    given. Raises ValueError if the data needs more than MAX_FRAGMENTS fragments.
    """
    if msg_id is None:
        msg_id = int.from_bytes(os.urandom(MSG_ID_BYTES), "big")
    total = fragment_count(len(data))
    if total > MAX_FRAGMENTS:
        raise ValueError(
            f"{len(data)} bytes needs {total} fragments; max is {MAX_FRAGMENTS} "
            "(use windowed ARQ for larger files)"
        )
    frames = [
        build_fragment(
            FrameType.DATA_FRAGMENT,
            msg_id,
            i,
            total,
            data[i * FRAGMENT_PAYLOAD_BYTES:(i + 1) * FRAGMENT_PAYLOAD_BYTES],
            key,
        )
        for i in range(total)
    ]
    return msg_id, total, frames


# --------------------------------------------------------------------------- #
# Reassembly                                                                  #
# --------------------------------------------------------------------------- #
class Reassembler:
    """Collects fragments arriving in any order, ignores duplicates, and reports
    which indices are still missing."""

    def __init__(self):
        self.total: int | None = None
        self._fragments: dict[int, bytes] = {}

    def add(self, index: int, payload: bytes, total: int) -> None:
        if self.total is None:
            self.total = total
        elif self.total != total:
            raise ReassemblyError(f"fragment total changed {self.total} -> {total}")
        if not 0 <= index < total:
            raise ReassemblyError(f"index {index} out of range 0..{total - 1}")
        self._fragments.setdefault(index, payload)  # first copy wins; duplicates ignored

    def missing(self) -> set[int]:
        if self.total is None:
            return set()
        return set(range(self.total)) - self._fragments.keys()

    def complete(self) -> bool:
        return self.total is not None and len(self._fragments) == self.total

    def data(self) -> bytes:
        if not self.complete():
            raise ReassemblyError("cannot reassemble: fragments still missing")
        return b"".join(self._fragments[i] for i in range(self.total))


# --------------------------------------------------------------------------- #
# ACK / NAK missing-fragment bitmap (MSB-first within a byte, matching the
# project's documented bit order)                                             #
# --------------------------------------------------------------------------- #
def missing_to_bitmap(missing, total: int) -> bytes:
    bitmap = bytearray((total + 7) // 8)
    for i in missing:
        if 0 <= i < total:
            bitmap[i >> 3] |= 1 << (7 - (i & 7))
    return bytes(bitmap)


def bitmap_to_missing(bitmap: bytes, total: int) -> set[int]:
    return {
        i for i in range(total)
        if i >> 3 < len(bitmap) and bitmap[i >> 3] & (1 << (7 - (i & 7)))
    }


# --------------------------------------------------------------------------- #
# ARQ endpoints (half-duplex: one side talks per turn)                         #
# --------------------------------------------------------------------------- #
class ArqSender:
    """Sends one message with selective-repeat retransmission.

    ``pending`` is the set of indices not yet confirmed delivered: it starts as
    everything, a NAK shrinks it to exactly the still-missing indices, and an
    ACK empties it. A lost reply leaves it unchanged, so the next turn simply
    resends whatever is still unconfirmed.
    """

    def __init__(self, data: bytes, key, msg_id: int | None = None):
        self.key = key
        self.msg_id, self.total, self._frames = fragment_data(data, key, msg_id)
        self.pending: set[int] = set(range(self.total))
        self.done = False
        self.rounds = 0

    def outbound(self) -> list[bytes]:
        """The fragment frames to transmit this turn (only the pending ones)."""
        return [self._frames[i] for i in sorted(self.pending)]

    def on_reply(self, frame_bytes: bytes) -> None:
        """Consume the receiver's ACK/NAK (or b"" when the reply was lost)."""
        self.rounds += 1
        if not frame_bytes:
            return
        try:
            reply = parse_fragment(frame_bytes, self.key)
        except (FramingError, DecryptionError, TransportError):
            return  # garbled reply: keep pending and resend next turn
        if reply.msg_id != self.msg_id:
            return
        if reply.frame_type == FrameType.CONTROL_ACK:
            self.pending.clear()
            self.done = True
        elif reply.frame_type == FrameType.CONTROL_NAK:
            self.pending = {
                i for i in bitmap_to_missing(reply.payload, reply.total)
                if 0 <= i < self.total
            }
            if not self.pending:
                self.done = True  # a NAK with nothing missing is an acknowledgement


class ArqReceiver:
    """Receives one message and produces the reverse-channel ACK/NAK."""

    def __init__(self, key):
        self.key = key
        self.reasm = Reassembler()
        self.msg_id: int | None = None

    def offer(self, frame_bytes: bytes) -> bool:
        """Feed one decoded frame. Returns True if it was a new data fragment for
        this message. Undecodable, foreign, or non-data frames are ignored."""
        try:
            frag = parse_fragment(frame_bytes, self.key)
        except (FramingError, DecryptionError, TransportError):
            return False
        if frag.frame_type != FrameType.DATA_FRAGMENT:
            return False
        if self.msg_id is None:
            self.msg_id = frag.msg_id
        elif frag.msg_id != self.msg_id:
            return False  # a different message; this phase is one message per session
        before = len(self.reasm._fragments)
        self.reasm.add(frag.index, frag.payload, frag.total)
        return len(self.reasm._fragments) > before

    def reply(self) -> bytes | None:
        """The ACK (complete) or NAK (missing bitmap) to send back, or None if no
        fragment has been heard yet and there is nothing to acknowledge."""
        if self.msg_id is None:
            return None
        total = self.reasm.total
        if self.reasm.complete():
            return build_fragment(FrameType.CONTROL_ACK, self.msg_id, 0, total, b"", self.key)
        bitmap = missing_to_bitmap(self.reasm.missing(), total)
        return build_fragment(FrameType.CONTROL_NAK, self.msg_id, 0, total, bitmap, self.key)

    def complete(self) -> bool:
        return self.reasm.complete()

    def data(self) -> bytes:
        return self.reasm.data()


# --------------------------------------------------------------------------- #
# Turn-taking driver                                                          #
# --------------------------------------------------------------------------- #
def run_transfer(data, key, forward, reverse, *, msg_id=None, max_rounds=ARQ_MAX_ROUNDS):
    """Drive a full half-duplex selective-repeat transfer and return the bytes.

    The medium is shared, so the two sides strictly alternate turns:
      * ``forward(frames) -> frames`` carries the sender's burst to the receiver,
      * ``reverse(frames) -> frames`` carries the receiver's single ACK/NAK back.
    Each may drop, reorder, duplicate or corrupt frames; that is where loss (and,
    for the live path, audio modulate/demodulate) is injected. Raises
    TransportError if ARQ cannot confirm delivery within ``max_rounds`` turns.
    """
    sender = ArqSender(data, key, msg_id=msg_id)
    receiver = ArqReceiver(key)
    for _ in range(max_rounds):
        for heard in forward(sender.outbound()):
            receiver.offer(heard)
        reply = receiver.reply()
        back = reverse([reply] if reply is not None else [])
        sender.on_reply(back[0] if back else b"")
        if sender.done:
            if not receiver.complete():  # pragma: no cover - ACK only exists when complete
                raise TransportError("sender acknowledged but receiver is incomplete")
            return receiver.data()
    raise TransportError(f"ARQ did not complete in {max_rounds} rounds")


# --------------------------------------------------------------------------- #
# Audio carrier (each fragment is its own discrete transmission)               #
# --------------------------------------------------------------------------- #
def through_audio(frames: list[bytes], profile=None) -> list[bytes]:
    """A lossless carrier that modulates each frame to FSK and demodulates it back.

    Used for in-memory WAV-equivalent loopback. A frame whose signal cannot be
    demodulated is simply not returned (the receiver treats it as missing),
    matching how a real dropped fragment behaves. ``profile`` None is the V1
    modem/demod path; a PhyProfile goes through phy (FEC, negotiated tones/rate).
    """
    heard = []
    for frame in frames:
        try:
            heard.append(_demodulate(_modulate(frame, profile), profile))
        except (DemodulationError, FramingError):  # FecError is a FramingError
            pass
    return heard


def _modulate(frame: bytes, profile):
    if profile is None:
        import modem
        return modem.modulate(frame)
    import phy
    return phy.modulate(frame, profile)


def _demodulate(samples, profile) -> bytes:
    if profile is None:
        import demod
        return demod.demodulate(samples)
    import phy
    return phy.demodulate(samples, profile)


def transfer_loopback(data: bytes, key, *, loss: float = 0.0, seed: int = 0, profile=None) -> bytes:
    """Run a whole transfer through the real FSK modem with no hardware, for CLI
    self-tests and demos. ``loss`` (0..1) drops that fraction of each forward
    burst so ARQ has to recover; the result must still equal ``data``. ``profile``
    selects the V2 PHY setting (None = classic V1)."""
    def carry(frames):
        return through_audio(frames, profile)

    if loss <= 0:
        return run_transfer(data, key, carry, carry)

    import numpy as np

    rng = np.random.default_rng(seed)

    def lossy_forward(frames):
        return carry([f for f in frames if rng.random() >= loss])

    return run_transfer(data, key, lossy_forward, carry)


# --------------------------------------------------------------------------- #
# Live audio turn-taking helpers (over-the-air; validated at M4, needs mic +   #
# speaker). Each fragment is its own discrete FSK transmission.                #
# --------------------------------------------------------------------------- #
def play_frame(frame: bytes, device=None, gap_seconds: float = TURN_GAP_SECONDS,
               profile=None) -> None:
    """Modulate one frame and play it, then hold a short silence gap so the far
    end can tell fragments (and turns) apart."""
    import time

    import modem

    modem.play(_modulate(frame, profile), device=device)
    if gap_seconds:
        time.sleep(gap_seconds)


def record_frame(seconds: float, device=None, profile=None) -> bytes | None:
    """Record a fixed window and demodulate one frame, or None if nothing decodes.

    Mirrors listener.record_and_decode's capture, but hands back the raw frame
    bytes for the transport receiver instead of decrypting to text.
    """
    import sounddevice as sd

    from common import SAMPLE_RATE

    audio = sd.rec(int(SAMPLE_RATE * seconds), samplerate=SAMPLE_RATE,
                   channels=1, dtype="float32", device=device)
    sd.wait()
    try:
        return _demodulate(audio[:, 0], profile)
    except (DemodulationError, FramingError):
        return None
