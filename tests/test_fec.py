"""V2 FEC + interleaving tests (Role 2): byte-level, no audio."""

import os

import numpy as np
import pytest

from common import FEC_BLOCK, FecError, FecLevel, FramingError, HEADER_BYTES, MAX_BODY, MIN_BODY
import fec
from framing import frame

CODED = [FecLevel.LIGHT, FecLevel.STRONG]


def _frame(n=MAX_BODY):
    return frame(os.urandom(n))


def _flip_bits(data: bytes, positions) -> bytes:
    out = bytearray(data)
    for p in positions:
        out[p // 8] ^= 0x80 >> (p % 8)
    return bytes(out)


def _corrupt_bytes(data: bytes, positions) -> bytes:
    out = bytearray(data)
    for p in positions:
        out[p] ^= 0xFF
    return bytes(out)


@pytest.mark.parametrize("level", list(FecLevel))
@pytest.mark.parametrize("body", [MIN_BODY, 100, 223, MAX_BODY])
def test_clean_round_trip_and_sizes(level, body):
    f = _frame(body)
    coded = fec.encode_frame(f, level)
    assert len(coded) == fec.coded_bytes(len(f), level)
    assert fec.decode_frame(coded, level) == (f, 0)


def test_none_is_a_pass_through():
    f = _frame()
    assert fec.encode_frame(f, FecLevel.NONE) == f


def test_block_sizes_are_even_and_capped():
    for level in CODED:
        data, _ = FEC_BLOCK[level]
        for n in range(MIN_BODY, MAX_BODY + 1):
            sizes = fec.block_sizes(n, level)
            assert sum(sizes) == n
            assert max(sizes) <= data
            assert max(sizes) - min(sizes) <= 1


# --------------------------------------------------------------------------- #
# Random bit errors at several severities                                     #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("level,ber,should_recover", [
    (FecLevel.LIGHT, 0.001, True),
    (FecLevel.LIGHT, 0.003, True),
    (FecLevel.STRONG, 0.005, True),
    (FecLevel.STRONG, 0.01, True),
    (FecLevel.STRONG, 0.05, False),
    (FecLevel.LIGHT, 0.03, False),
])
def test_random_bit_errors(level, ber, should_recover):
    rng = np.random.default_rng(int(ber * 1e4) + level)
    f = _frame()
    coded = fec.encode_frame(f, level)
    n_bits = len(coded) * 8
    noisy = _flip_bits(coded, rng.choice(n_bits, int(n_bits * ber), replace=False))
    if should_recover:
        decoded, corrected = fec.decode_frame(noisy, level)
        assert decoded == f
        assert corrected > 0
    else:
        with pytest.raises(FramingError):  # FecError, or a bad header CRC
            fec.decode_frame(noisy, level)


def test_uncoded_frame_does_not_survive_one_bit_error():
    f = _frame()
    noisy = _flip_bits(f, [HEADER_BYTES * 8 + 100])
    decoded, _ = fec.decode_frame(noisy, FecLevel.NONE)
    assert decoded != f  # nothing corrects it; the GCM tag has to reject it


# --------------------------------------------------------------------------- #
# Burst errors: interleaving spreads them across blocks                        #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("level,burst,should_recover", [
    (FecLevel.LIGHT, 16, True),       # 8 blocks x 4 correctable
    (FecLevel.LIGHT, 32, True),
    (FecLevel.STRONG, 64, True),      # 16 blocks x 8 correctable
    (FecLevel.STRONG, 128, True),
    (FecLevel.STRONG, 200, False),
])
def test_burst_errors(level, burst, should_recover):
    f = _frame()
    coded = fec.encode_frame(f, level)
    start = fec.header_coded_bytes(level) + 37  # inside the body, off any block edge
    noisy = _corrupt_bytes(coded, range(start, start + burst))
    if should_recover:
        assert fec.decode_frame(noisy, level)[0] == f
    else:
        with pytest.raises(FecError):
            fec.decode_frame(noisy, level)


def test_interleaving_spreads_a_burst_evenly():
    sizes = [48] * 16
    blocks = [bytes([i]) * n for i, n in enumerate(sizes)]
    stream = fec.interleave(blocks)
    assert fec.deinterleave(stream, sizes) == blocks
    hit = _corrupt_bytes(stream, range(100, 164))  # 64-byte burst
    per_block = [sum(a != b for a, b in zip(x, y)) for x, y in zip(fec.deinterleave(hit, sizes), blocks)]
    assert max(per_block) == 64 // 16


def test_same_burst_without_interleaving_would_be_fatal():
    """The burst test above only passes because of interleaving: 64 bad bytes
    in one 48-byte STRONG codeword is far past its 8-byte limit."""
    data, parity = FEC_BLOCK[FecLevel.STRONG]
    block = bytes(fec._codec(parity).encode(os.urandom(data)))
    with pytest.raises(FecError):
        fec._decode(_corrupt_bytes(block, range(0, parity // 2 + 1)), parity)


def test_header_errors_are_corrected():
    f = _frame()
    for level in CODED:
        coded = fec.encode_frame(f, level)
        noisy = _corrupt_bytes(coded, range(FEC_BLOCK[level][1] // 2))
        assert fec.decode_frame(noisy, level)[0] == f


def test_silence_never_decodes_as_a_header():
    for level in CODED:
        with pytest.raises(FramingError):
            fec.decode_frame(bytes(fec.coded_bytes(HEADER_BYTES + MAX_BODY, level)), level)


def test_truncated_coded_frame_raises():
    f = _frame()
    coded = fec.encode_frame(f, FecLevel.STRONG)
    with pytest.raises(FecError):
        fec.decode_frame(coded[:-1], FecLevel.STRONG)
