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
fragment header) are defined near the end of this file and owned by Role 3.
The V2 PHY's negotiable parameter set (tone pairs, symbol rates, FEC levels,
PhyProfile, BASELINE_PROFILE) follows it and is owned by Role 2:
    phy.modulate(frame, profile) -> np.ndarray               FEC-encode + FSK at the profile
    phy.demodulate(samples, profile) -> bytes                corrected frame; raises FecError (a FramingError)
"""

from dataclasses import dataclass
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


# ===========================================================================
# V2 PHY (Role 2): negotiable parameter set
# ---------------------------------------------------------------------------
# Step 0 item "negotiable parameter set". Additive like the transport block
# above. A session runs at one PhyProfile = tone pair + symbol duration + FEC
# strength. The handshake and the channel probe always run at BASELINE_PROFILE;
# the probe then negotiates up. CLASSIC_PROFILE is exactly V1 on the wire.
#
# FEC sits between framing and modulation, so it adds air time, not bytes to
# the frame: FRAGMENT_PAYLOAD_BYTES (475) is unchanged.
# ===========================================================================


class TonePair(IntEnum):
    AUDIBLE = 0                 # V1's F0/F1
    NEAR_ULTRASONIC = 1         # quieter to adult ears; same volume rules apply


# Every tone completes a whole number of cycles in every symbol duration, and
# each pair's spacing is a multiple of 1/symbol, so the two tones stay
# orthogonal at both rates. 17/19 kHz matches detection_eval/bands.py.
TONE_HZ = {
    TonePair.AUDIBLE: (F0, F1),
    TonePair.NEAR_ULTRASONIC: (17000, 19000),
}


class SymbolRate(IntEnum):
    SLOW = 0                    # 10 ms -> 100 bit/s (V1)
    FAST = 1                    # 5 ms -> 200 bit/s


SYMBOL_RATE_SECONDS = {SymbolRate.SLOW: 0.010, SymbolRate.FAST: 0.005}


class FecLevel(IntEnum):
    NONE = 0                    # no coding (classic mode)
    LIGHT = 1                   # RS(72,64): 12.5% overhead, fixes 4 bytes per block
    STRONG = 2                  # RS(48,32): 50% overhead, fixes 8 bytes per block


# (data bytes per Reed-Solomon block, parity bytes per block)
FEC_BLOCK = {
    FecLevel.NONE: (0, 0),
    FecLevel.LIGHT: (64, 8),
    FecLevel.STRONG: (32, 16),
}


@dataclass(frozen=True)
class PhyProfile:
    """One negotiated PHY setting. ``code`` packs it into the single byte the
    probe reply carries: tone_pair << 4 | rate << 2 | fec."""

    tone_pair: TonePair
    rate: SymbolRate
    fec: FecLevel

    @property
    def code(self) -> int:
        return self.tone_pair << 4 | self.rate << 2 | self.fec

    @classmethod
    def from_code(cls, code: int) -> "PhyProfile":
        """Raises ValueError for a byte that names no valid profile."""
        if not 0 <= code <= 0xFF or code & 0b11000000:
            raise ValueError(f"bad PHY profile code {code:#x}")
        return cls(TonePair(code >> 4), SymbolRate(code >> 2 & 0b11), FecLevel(code & 0b11))

    @property
    def tones(self) -> tuple[int, int]:
        return TONE_HZ[self.tone_pair]

    @property
    def symbol_seconds(self) -> float:
        return SYMBOL_RATE_SECONDS[self.rate]

    @property
    def samples_per_symbol(self) -> int:
        return round(SAMPLE_RATE * self.symbol_seconds)

    @property
    def bit_rate(self) -> float:
        return 1 / self.symbol_seconds

    @property
    def net_bit_rate(self) -> float:
        """Frame bits per second once FEC parity is paid for."""
        data, parity = FEC_BLOCK[self.fec]
        return self.bit_rate * (data / (data + parity) if parity else 1.0)


CLASSIC_PROFILE = PhyProfile(TonePair.AUDIBLE, SymbolRate.SLOW, FecLevel.NONE)
BASELINE_PROFILE = PhyProfile(TonePair.AUDIBLE, SymbolRate.SLOW, FecLevel.STRONG)


class FecError(FramingError):
    """More symbol errors than the frame's FEC can correct. A FramingError, so
    every V1 receiver that already catches FramingError handles it."""


# ===========================================================================
# V2 handshake wire format (Role 1 messages, carried by the session layer)
# ---------------------------------------------------------------------------
# Sent at BASELINE_PROFILE before any key exists, so these frames are NOT
# encrypted. That is safe: SPAKE2 messages reveal nothing about the password,
# and the confirmations are MACs under the derived key. Three messages:
#     initiator -> responder   INITIATOR_SHARE    session id + SPAKE2 share
#     responder -> initiator   RESPONDER_SHARE    session id + SPAKE2 share + confirmation
#     initiator -> responder   INITIATOR_CONFIRM  confirmation
# ABORT tells the responder the initiator rejected its confirmation (wrong
# password), so it can fail fast instead of timing out.
# Body: TYPE(1) = CONTROL_HANDSHAKE | STEP(1) | LEN(2) | PAYLOAD | zero padding to MIN_BODY
# ===========================================================================


class HandshakeStep(IntEnum):
    INITIATOR_SHARE = 0
    RESPONDER_SHARE = 1
    INITIATOR_CONFIRM = 2
    ABORT = 3


HANDSHAKE_HEADER_BYTES = 4      # TYPE, STEP, LEN(2)
HANDSHAKE_ATTEMPTS = 3          # initiator restarts the exchange this many times on silence
