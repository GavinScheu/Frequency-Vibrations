"""V2 forward error correction and interleaving (Role 2).

Sits between framing and modulation (phy.modulate calls encode_frame):

    coded = RS(header) || interleave(RS(block_0), ..., RS(block_k-1))

The 4-byte length+CRC header gets its own short codeword so the receiver can
correct it first, learn the body length, and from that compute exactly how many
coded bytes follow. The body is split into k blocks of at most FEC_BLOCK data
bytes (sizes differ by at most one), each Reed-Solomon encoded, then the blocks
are interleaved byte by byte: a burst of B bad bytes lands as about B/k errors
in each block instead of B errors in one, so k times the burst is correctable.

FecLevel.NONE is a pass-through, so CLASSIC_PROFILE stays V1 byte for byte.
Whatever RS mis-corrects is still caught downstream: the header by its CRC, the
body by the AES-GCM tag.
"""

from functools import lru_cache

import reedsolo

from common import FEC_BLOCK, FecError, FecLevel, HEADER_BYTES
from framing import parse_header


@lru_cache(maxsize=None)
def _codec(parity: int) -> reedsolo.RSCodec:
    return reedsolo.RSCodec(parity)


def _decode(codeword: bytes, parity: int) -> tuple[bytes, int]:
    """Return (message, bytes corrected) or raise FecError."""
    try:
        message, _, errata = _codec(parity).decode(codeword)
    except reedsolo.ReedSolomonError:
        raise FecError("more errors than FEC can correct") from None
    return bytes(message), len(errata)


# --------------------------------------------------------------------------- #
# Sizes (both ends compute them from the body length alone)                   #
# --------------------------------------------------------------------------- #
def block_sizes(length: int, fec: FecLevel) -> list[int]:
    """Data bytes in each RS block of a ``length``-byte body."""
    data, _ = FEC_BLOCK[fec]
    k = max(1, -(-length // data))
    base, extra = divmod(length, k)
    return [base + 1 if i < extra else base for i in range(k)]


def header_coded_bytes(fec: FecLevel) -> int:
    return HEADER_BYTES + FEC_BLOCK[fec][1]


def body_coded_bytes(length: int, fec: FecLevel) -> int:
    if fec == FecLevel.NONE:
        return length
    return length + FEC_BLOCK[fec][1] * len(block_sizes(length, fec))


def coded_bytes(frame_len: int, fec: FecLevel) -> int:
    """Bytes on the air (after sync) for a ``frame_len``-byte frame."""
    return header_coded_bytes(fec) + body_coded_bytes(frame_len - HEADER_BYTES, fec)


# --------------------------------------------------------------------------- #
# Interleaving                                                                #
# --------------------------------------------------------------------------- #
def interleave(blocks: list[bytes]) -> bytes:
    """Read the blocks column by column: byte 0 of each block, then byte 1, ..."""
    out = bytearray()
    for j in range(max(map(len, blocks))):
        for block in blocks:
            if j < len(block):
                out.append(block[j])
    return bytes(out)


def deinterleave(data: bytes, sizes: list[int]) -> list[bytes]:
    """Undo interleave() given each block's length."""
    if len(data) != sum(sizes):
        raise FecError(f"expected {sum(sizes)} interleaved bytes, got {len(data)}")
    blocks = [bytearray() for _ in sizes]
    pos = 0
    for j in range(max(sizes)):
        for block, size in zip(blocks, sizes):
            if j < size:
                block.append(data[pos])
                pos += 1
    return [bytes(b) for b in blocks]


# --------------------------------------------------------------------------- #
# Encode / decode                                                             #
# --------------------------------------------------------------------------- #
def encode_header(header: bytes, fec: FecLevel) -> bytes:
    if fec == FecLevel.NONE:
        return bytes(header)
    return bytes(_codec(FEC_BLOCK[fec][1]).encode(header))


def decode_header(coded: bytes, fec: FecLevel) -> tuple[bytes, int]:
    """Return (4-byte header, bytes corrected). The caller still checks its CRC."""
    if fec == FecLevel.NONE:
        return bytes(coded), 0
    return _decode(coded, FEC_BLOCK[fec][1])


def encode_body(body: bytes, fec: FecLevel) -> bytes:
    if fec == FecLevel.NONE:
        return bytes(body)
    codec = _codec(FEC_BLOCK[fec][1])
    blocks, pos = [], 0
    for size in block_sizes(len(body), fec):
        blocks.append(bytes(codec.encode(body[pos:pos + size])))
        pos += size
    return interleave(blocks)


def decode_body(coded: bytes, length: int, fec: FecLevel) -> tuple[bytes, int]:
    """Return (``length``-byte body, bytes corrected) or raise FecError."""
    if fec == FecLevel.NONE:
        return bytes(coded[:length]), 0
    parity = FEC_BLOCK[fec][1]
    sizes = block_sizes(length, fec)
    blocks = deinterleave(coded, [s + parity for s in sizes])
    body, corrected = bytearray(), 0
    for block in blocks:
        message, fixed = _decode(block, parity)
        body += message
        corrected += fixed
    return bytes(body), corrected


def encode_frame(frame: bytes, fec: FecLevel) -> bytes:
    """Frame bytes (header + body) -> coded bytes to modulate."""
    return encode_header(frame[:HEADER_BYTES], fec) + encode_body(frame[HEADER_BYTES:], fec)


def decode_frame(coded: bytes, fec: FecLevel) -> tuple[bytes, int]:
    """Coded bytes -> (frame bytes, bytes corrected). Raises FecError when a
    block is uncorrectable and FramingError when the corrected header is bad."""
    h = header_coded_bytes(fec)
    header, fixed_h = decode_header(coded[:h], fec)
    length = parse_header(header)
    body_len = body_coded_bytes(length, fec)
    if len(coded) < h + body_len:
        raise FecError(f"coded frame truncated: have {len(coded) - h} of {body_len} body bytes")
    body, fixed_b = decode_body(coded[h:h + body_len], length, fec)
    return header + body, fixed_h + fixed_b
