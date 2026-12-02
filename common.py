"""Shared constants and interfaces for the whole team.

Change anything here only by team agreement (Step 0 of the task plan).

Interfaces:
    crypto.encrypt(plaintext: str, key: bytes) -> bytes      nonce + ciphertext + tag
    crypto.decrypt(blob: bytes, key: bytes) -> str           raises DecryptionError
    crypto.load_key(path: str | None = None) -> bytes        falls back to $FV_KEY_PATH; binary or hex file
    crypto.key_fingerprint(key: bytes) -> str                'xxxx-xxxx', safe to print
    framing.frame(body: bytes) -> bytes                      length + header CRC + body
    framing.parse_header(header: bytes) -> int               body length; raises FramingError
    framing.deframe(data: bytes) -> bytes                    raises FramingError
    modem.modulate(frame: bytes) -> np.ndarray               preamble + sync + frame, float32 samples
    modem.write_wav(path: str, samples: np.ndarray) -> None  mono 16-bit PCM at SAMPLE_RATE
    modem.read_wav(path: str) -> np.ndarray                  float32 in [-1, 1]
    modem.play(samples: np.ndarray, device: int | None = None) -> None
    demod.demodulate(samples: np.ndarray) -> bytes           frame bytes; raises DemodulationError or FramingError

Every failure a receiver can hit is one of DemodulationError, FramingError,
or DecryptionError, so receive.py catches exactly those three.

V2 adds a transport layer (fragmentation, reassembly, reverse-channel ARQ) on
top of the unchanged V1 PHY; its shared pieces (the frame-type field and the
fragment header) are defined at the end of this file and owned by Role 3.
"""

from enum import IntEnum

# Audio / modem
SAMPLE_RATE = 48000             # Hz; switch everyone to 44100 if a device refuses 48k
F0 = 2000                       # Hz, tone for bit 0
F1 = 3000                       # Hz, tone for bit 1
SYMBOL_SECONDS = 0.010          # 10 ms -> 100 bits/s
SAMPLES_PER_SYMBOL = int(SAMPLE_RATE * SYMBOL_SECONDS)  # 480
PREAMBLE_BITS = [0, 1] * 8      # 16 alternating bits for symbol timing
SYNC_BYTE = 0x7E                # marks the start of the length field
# Bit order: most significant bit first (np.unpackbits / np.packbits default)

# Framing
LENGTH_BYTES = 2                # big-endian body length
CRC_BYTES = 2                   # CRC-16/CCITT-FALSE over the length field
CRC_INIT = 0xFFFF               # binascii.crc_hqx(header, CRC_INIT); nonzero so an all-zero header fails
HEADER_BYTES = LENGTH_BYTES + CRC_BYTES
MAX_BODY = 512                  # reject any length field above this

# Longest possible transmission (preamble + sync + max frame), about 41.5 s at 10 ms symbols.
# Receivers cap any single recording at a little more than this.
MAX_FRAME_SECONDS = (len(PREAMBLE_BITS) + 8 + (HEADER_BYTES + MAX_BODY) * 8) * SYMBOL_SECONDS

# Crypto
KEY_BYTES = 32                  # AES-256
NONCE_BYTES = 12                # GCM nonce
TAG_BYTES = 16                  # GCM tag
KEY_ENV_VAR = "FV_KEY_PATH"     # fallback when --key is not given

# Smallest valid body (an empty message): anything shorter is noise
MIN_BODY = NONCE_BYTES + TAG_BYTES
# Largest plaintext (in UTF-8 bytes) that still fits in one frame
MAX_PLAINTEXT = MAX_BODY - NONCE_BYTES - TAG_BYTES


class DecryptionError(Exception):
    """Wrong key, tampered blob, or corrupted ciphertext."""


class FramingError(Exception):
    """Bad header CRC, length outside MIN_BODY..MAX_BODY, or truncated frame."""


class DemodulationError(Exception):
    """No preamble found, or the recording ended before the frame did."""


# ===========================================================================
# V2 transport (Role 3 / Jacob): frame-type field + fragment header
# ---------------------------------------------------------------------------
# Step 0 of the V2 plan. Additive: nothing above this line changes, so every V1
# constant, class and test is untouched. Roles 1 (crypto/PAKE control messages)
# and 2 (probe/negotiation messages) build against FrameType, so it lands first.
# ===========================================================================


class FrameType(IntEnum):
    """The kind of message a frame carries, stored as the first byte of the
    (encrypted) transport payload. Control values are reserved now so Roles 1
    and 2 can build against them; this phase uses only ACK, NAK and
    DATA_FRAGMENT."""

    CONTROL_PROBE = 0           # Role 2: channel probe (SNR/noise sounding)
    CONTROL_PROBE_REPLY = 1     # Role 2: probe measurement reported back
    CONTROL_HANDSHAKE = 2       # Role 1: PAKE handshake message
    CONTROL_ACK = 3             # Role 3: receiver has every fragment
    CONTROL_NAK = 4             # Role 3: receiver is missing some fragments
    DATA_FRAGMENT = 5           # Role 3: one numbered fragment of a message


# Transport header, carried *inside* the encrypted fragment body so it is both
# authenticated and hidden from the detector:
#     TYPE(1) | MSG_ID(4) | FRAG_INDEX(2) | FRAG_TOTAL(2) | PAYLOAD
TYPE_BYTES = 1                  # a FrameType value
MSG_ID_BYTES = 4                # identifies one message/file within a session
FRAG_INDEX_BYTES = 2            # this fragment's position, 0-based, big-endian
FRAG_TOTAL_BYTES = 2            # total fragments in the message, big-endian
TRANSPORT_HEADER_BYTES = TYPE_BYTES + MSG_ID_BYTES + FRAG_INDEX_BYTES + FRAG_TOTAL_BYTES  # 9

# Largest file-data chunk that still fits one frame once the transport header is
# prepended to the plaintext that AEAD encrypts (MAX_PLAINTEXT caps that plaintext).
FRAGMENT_PAYLOAD_BYTES = MAX_PLAINTEXT - TRANSPORT_HEADER_BYTES  # 484 - 9 = 475

# A NAK reports missing fragments as a bitmap (one bit per index) behind the
# 4-byte message id, and the whole NAK must still fit one fragment payload. That
# bounds how many fragments a single message may have without windowed ARQ.
NAK_BITMAP_MAX_BYTES = FRAGMENT_PAYLOAD_BYTES - MSG_ID_BYTES  # 471
MAX_FRAGMENTS = NAK_BITMAP_MAX_BYTES * 8                       # 3768 (~1.75 MB/session)

# Selective-repeat ARQ tuning (local to transport; change by team agreement).
ARQ_MAX_ROUNDS = 8              # give up after this many retransmit rounds
ACK_TIMEOUT_SECONDS = 5.0       # a talker waits this long for the reverse reply
TURN_GAP_SECONDS = 0.5          # silence that hands the turn to the other side


class TransportError(Exception):
    """A fragment/control frame was malformed, or ARQ could not complete."""


class ReassemblyError(Exception):
    """Fragments could not be reassembled (incomplete, or a conflicting total)."""
