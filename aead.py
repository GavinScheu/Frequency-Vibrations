"""Binary AES-256-GCM, for the V2 transport layer (Jacob).

V1's ``crypto.encrypt``/``decrypt`` take and return ``str`` (UTF-8), so they
cannot carry the arbitrary bytes of a file fragment: most byte sequences are not
valid UTF-8 and would fail ``.decode``. This module is the bytes-in / bytes-out
counterpart, used per fragment and per control frame.

It is deliberately a *separate* file from ``crypto.py``: Role 1 is rewriting
``crypto.py`` for the PAKE handshake and session keys, and keeping transport's
AEAD out of that file avoids a merge conflict. Both take ``key: bytes``, so the
session key Role 1 derives flows in here unchanged. The two can be consolidated
in a later, deliberate cleanup once both branches have merged.

The algorithm, nonce size and tag size match ``crypto.py`` exactly, so a frame
produced here is wire-compatible with the V1 framing/modulation below it.
"""

import os
import struct

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag

from common import (
    DecryptionError,
    KEY_BYTES,
    MAX_BODY,
    MAX_PLAINTEXT,
    MIN_BODY,
    NONCE_BYTES,
    TAG_BYTES,
)


def _check_key(key: bytes) -> None:
    # AESGCM silently accepts 16- and 24-byte keys (AES-128/192); insist on AES-256,
    # the same rule crypto.py enforces.
    if len(key) != KEY_BYTES:
        raise ValueError(f"key is {len(key)} bytes; need {KEY_BYTES}")


def _length_aad(blob_len: int) -> bytes:
    """The 2-byte frame body length, authenticated as associated data.

    Mirrors ``crypto.length_aad``: the body length is fully determined by the
    plaintext length (NONCE + len(plaintext) + TAG), so both sides recompute it
    and it binds the ciphertext to its framed length.
    """
    return struct.pack(">H", blob_len)


def encrypt_bytes(data: bytes, key: bytes) -> bytes:
    """Return nonce + ciphertext + tag for arbitrary ``data`` bytes.

    Raises ValueError if ``data`` is longer than MAX_PLAINTEXT (one frame's worth).
    """
    _check_key(key)
    if len(data) > MAX_PLAINTEXT:
        raise ValueError(f"data is {len(data)} bytes; max is {MAX_PLAINTEXT}")
    nonce = os.urandom(NONCE_BYTES)
    aad = _length_aad(NONCE_BYTES + len(data) + TAG_BYTES)  # the framed body length
    return nonce + AESGCM(key).encrypt(nonce, data, aad)


def decrypt_bytes(blob: bytes, key: bytes) -> bytes:
    """Reverse ``encrypt_bytes``. Raises DecryptionError on a wrong key or tampering.

    Returns the raw bytes; unlike ``crypto.decrypt`` it does not UTF-8 decode,
    because fragments carry binary data.
    """
    _check_key(key)
    if not MIN_BODY <= len(blob) <= MAX_BODY:
        raise DecryptionError(f"blob is {len(blob)} bytes; must be {MIN_BODY}..{MAX_BODY}")
    nonce, ct = blob[:NONCE_BYTES], blob[NONCE_BYTES:]
    try:
        return AESGCM(key).decrypt(nonce, ct, _length_aad(len(blob)))
    except InvalidTag:
        raise DecryptionError("authentication failed (wrong key or corrupted fragment)") from None
