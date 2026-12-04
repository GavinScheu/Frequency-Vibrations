"""Offline FSK receiver demodulation (Person 3).

The preamble search and the drift-following symbol reader are shared with the
V2 receiver (phy.locate_preamble, phy.SymbolReader); this module supplies V1's
tones and symbol length from common.py. They are read at import time, which is
how measure_ber.py benchmarks other symbol lengths (it patches common and
reloads this module).
"""

from common import F0, F1, HEADER_BYTES, PREAMBLE_BITS, SAMPLES_PER_SYMBOL
from framing import parse_header
import phy

_TONES = phy.make_tones(F0, F1, SAMPLES_PER_SYMBOL)
_PREAMBLE_SYMBOLS = len(PREAMBLE_BITS) + 8  # preamble + sync byte


def demodulate(samples) -> bytes:
    """Decode a recording into frame bytes, excluding preamble and sync.

    Raises DemodulationError if a preamble is absent or the recording ends
    before the complete frame. Header validation errors propagate as FramingError.
    """
    audio = phy.as_audio(samples)
    start = phy.locate_preamble(audio, _TONES) + _PREAMBLE_SYMBOLS * SAMPLES_PER_SYMBOL
    reader = phy.SymbolReader(audio, start, _TONES)
    header = reader.read_bytes(HEADER_BYTES)
    body_length = parse_header(header)
    return header + reader.read_bytes(body_length)
