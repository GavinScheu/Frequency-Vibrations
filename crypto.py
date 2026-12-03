"""AES-256-GCM encryption, pre-shared key loading, and V2 PAKE (Gavin).

Classic V1 uses `load_key`, `encrypt`, and `decrypt`. V2 can create a fresh
session key with `PakeSession`, `begin_pake`, and `respond_pake`; that key is
passed unchanged to `aead.encrypt_bytes`/`decrypt_bytes`.
"""

import hashlib
import os
import stat
import struct
import sys
import hmac as stdlib_hmac
from dataclasses import dataclass

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, hmac
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from spake2 import SPAKE2_A, SPAKE2_B

from common import (
    DecryptionError,
    KEY_BYTES,
    KEY_ENV_VAR,
    MAX_BODY,
    MAX_PLAINTEXT,
    MIN_BODY,
    NONCE_BYTES,
    TAG_BYTES,
)

MAX_KEY_FILE = 1024  # a key file is 32 bytes binary or 64 hex chars; refuse to read anything huge
PAKE_SESSION_ID_BYTES = 32
PAKE_CONFIRMATION_BYTES = 32
PAKE_CONTEXT = b"Frequency-Vibrations-V2-SPAKE2-HKDF"


class PakeError(Exception):
    """The password-authenticated handshake failed or could not be confirmed."""


@dataclass(frozen=True)
class PakeResult:
    session_key: bytes
    confirmation: bytes


class PakeSession:
    """One side of a SPAKE2 exchange followed by key-confirmation.

    The initiator calls begin_pake(), the responder calls respond_pake() with
    the initiator's initial message, and both exchange start() and finish().
    """

    def __init__(self, password: str | bytes, initiator: bool,
                 session_id: bytes | None = None):
        if isinstance(password, str):
            password = password.encode("utf-8")
        if not isinstance(password, bytes) or not password:
            raise PakeError("PAKE password must be a non-empty string or bytes")
        if session_id is None:
            session_id = os.urandom(PAKE_SESSION_ID_BYTES)
        if len(session_id) != PAKE_SESSION_ID_BYTES:
            raise PakeError("PAKE session id must be 32 bytes")

        self.initiator = initiator
        self.session_id = session_id
        self._password = password
        self._outbound = None
        self._inbound = None
        self._session_key = None
        self._confirmation = None
        self._expected_peer = None

        initiator_id = b"FV-V2-initiator"
        responder_id = b"FV-V2-responder"
        state = SPAKE2_A if initiator else SPAKE2_B
        self._spake = state(
            password,
            idA=initiator_id,
            idB=responder_id,
        )

    def start(self) -> bytes:
        """Return the wire message containing session id and the SPAKE2 share."""
        if self._outbound is not None:
            raise PakeError("PAKE start() can only be called once")
        self._outbound = self._spake.start()
        return self.session_id + self._outbound

    def finish(self, peer_message: bytes) -> PakeResult:
        """Consume the peer share and return the session key plus confirmation."""
        if len(peer_message) < PAKE_SESSION_ID_BYTES + 1:
            raise PakeError("malformed PAKE message")
        peer_session_id = peer_message[:PAKE_SESSION_ID_BYTES]
        peer_share = peer_message[PAKE_SESSION_ID_BYTES:]
        if peer_session_id != self.session_id:
            raise PakeError("PAKE session id mismatch")
        if self._outbound is None:
            raise PakeError("call start() before finish()")
        if self._session_key is not None:
            raise PakeError("PAKE finish() can only be called once")

        try:
            spake_key = self._spake.finish(peer_share)
        except Exception as e:
            raise PakeError("PAKE exchange failed") from e

        # One HKDF call, two independent keys: the session key never doubles as
        # the MAC key for confirmation.
        okm = HKDF(
            algorithm=hashes.SHA256(),
            length=2 * KEY_BYTES,
            salt=self.session_id,
            info=PAKE_CONTEXT,
        ).derive(spake_key)
        session_key, confirm_key = okm[:KEY_BYTES], okm[KEY_BYTES:]

        if self.initiator:
            initiator_share = self._outbound
            responder_share = peer_share
        else:
            initiator_share = peer_share
            responder_share = self._outbound
        transcript = (
            b"Frequency-Vibrations-V2"
            + self.session_id
            + initiator_share
            + responder_share
        )
        # Each side's confirmation names its role, so a peer can't pass by
        # echoing our own confirmation back to us (a reflection attack).
        mine, theirs = (_INITIATOR, _RESPONDER) if self.initiator else (_RESPONDER, _INITIATOR)
        confirmation = _confirm(confirm_key, mine, transcript)

        self._session_key = session_key
        self._confirmation = confirmation
        self._expected_peer = _confirm(confirm_key, theirs, transcript)
        self._inbound = peer_share
        return PakeResult(session_key=session_key, confirmation=confirmation)

    def verify_confirmation(self, peer_confirmation: bytes) -> None:
        """Require the peer to prove it derived the same confirmed session key."""
        if self._confirmation is None:
            raise PakeError("finish the PAKE exchange before confirming")
        if not isinstance(peer_confirmation, bytes):
            raise PakeError("malformed PAKE confirmation")
        if len(peer_confirmation) != PAKE_CONFIRMATION_BYTES:
            raise PakeError("malformed PAKE confirmation")
        if not stdlib_hmac.compare_digest(peer_confirmation, self._expected_peer):
            raise PakeError("wrong password or mismatched PAKE transcript")


_INITIATOR = b"initiator"
_RESPONDER = b"responder"


def _confirm(confirm_key: bytes, role: bytes, transcript: bytes) -> bytes:
    mac = hmac.HMAC(confirm_key, hashes.SHA256())
    mac.update(b"confirmation:" + role + transcript)
    return mac.finalize()


def begin_pake(password: str | bytes, initiator: bool = True) -> PakeSession:
    """Create a fresh initiator or responder PAKE session."""
    return PakeSession(password, initiator=initiator)


def respond_pake(password: str | bytes, initiator_message: bytes) -> PakeSession:
    """Create the responder side after receiving the initiator's start message."""
    if len(initiator_message) < PAKE_SESSION_ID_BYTES + 1:
        raise PakeError("malformed initiator PAKE message")
    return PakeSession(
        password,
        initiator=False,
        session_id=initiator_message[:PAKE_SESSION_ID_BYTES],
    )


def derive_session_key(spake_shared_secret: bytes, session_id: bytes,
                       context: bytes = PAKE_CONTEXT) -> bytes:
    """Derive an AES-256 session key from an accepted PAKE shared secret."""
    if len(session_id) != PAKE_SESSION_ID_BYTES:
        raise PakeError("PAKE session id must be 32 bytes")
    return HKDF(
        algorithm=hashes.SHA256(),
        length=KEY_BYTES,
        salt=session_id,
        info=context,
    ).derive(spake_shared_secret)


def load_key(path: str | None = None) -> bytes:
    """Read the pre-shared key from `path`, or from $FV_KEY_PATH if no path is given.

    Accepts a 32-byte binary file or a 64-character hex text file (whitespace
    ignored). Raises ValueError unless the result is exactly KEY_BYTES bytes.
    Warns on stderr if the file is readable by other users or may sync to the cloud.
    """
    path = path or os.environ.get(KEY_ENV_VAR)
    if not path:
        raise ValueError(f"no key: pass --key or set {KEY_ENV_VAR}")

    with open(path, "rb") as f:
        raw = f.read(MAX_KEY_FILE + 1)
        mode = os.fstat(f.fileno()).st_mode
    if len(raw) > MAX_KEY_FILE:
        raise ValueError(f"{path}: too large to be a key file")

    if len(raw) == KEY_BYTES:
        key = raw
    else:
        try:
            key = bytes.fromhex(raw.decode("ascii"))
        except (UnicodeDecodeError, ValueError):
            raise ValueError(f"{path}: not a {KEY_BYTES}-byte binary key or a hex key") from None
        if len(key) != KEY_BYTES:
            raise ValueError(f"{path}: hex key is {len(key)} bytes; need {KEY_BYTES}")

    loose_permissions = (
        os.name != "nt"
        and stat.S_IMODE(mode) & (stat.S_IRWXG | stat.S_IRWXO)
    )
    if loose_permissions:
        print(f"warning: {path} is accessible by other users; run: chmod 600 {path}", file=sys.stderr)
    warn_if_synced(path)
    return key


def _under(path: str, folder: str) -> bool:
    return path == folder or path.startswith(folder + os.sep)


def synced_folder(path: str, home: str | None = None) -> str | None:
    """Name the cloud service `path` may sync to, or None.

    Checks iCloud Drive, macOS CloudStorage (Dropbox, OneDrive, Google Drive),
    and Desktop/Documents when iCloud "Desktop & Documents" appears to be on.
    """
    home = os.path.realpath(home or os.path.expanduser("~"))
    path = os.path.realpath(path)
    icloud = os.path.join(home, "Library", "Mobile Documents")
    if _under(path, icloud):
        return "iCloud Drive"
    if _under(path, os.path.join(home, "Library", "CloudStorage")):
        return "cloud storage"
    for name in ("Desktop", "Documents"):
        if (_under(path, os.path.join(home, name))
                and os.path.isdir(os.path.join(icloud, "com~apple~CloudDocs", name))):
            return "iCloud Desktop & Documents"
    return None


def warn_if_synced(path: str) -> None:
    """Print a stderr warning if the key file at `path` may be uploaded to a cloud service."""
    label = synced_folder(path)
    if label:
        print(f"warning: {path} may sync to {label}; keep keys outside synced folders "
              f"and use --key or ${KEY_ENV_VAR}", file=sys.stderr)


def key_fingerprint(key: bytes) -> str:
    """Short SHA-256 fingerprint ('xxxx-xxxx') to check two computers hold the same key."""
    h = hashlib.sha256(key).hexdigest()[:8]
    return f"{h[:4]}-{h[4:]}"


def length_aad(blob_len: int) -> bytes:
    """The 2-byte length field that framing will put in the header, used as GCM aad.

    The body length is fully determined by the plaintext length
    (NONCE_BYTES + len(plaintext) + TAG_BYTES), so both encrypt and decrypt can
    compute it themselves and the agreed signatures don't need an aad argument.
    """
    return struct.pack(">H", blob_len)


def _check_key(key: bytes) -> None:
    # AESGCM silently accepts 16- and 24-byte keys (AES-128/192); insist on AES-256
    if len(key) != KEY_BYTES:
        raise ValueError(f"key is {len(key)} bytes; need {KEY_BYTES}")


def encrypt(plaintext: str, key: bytes) -> bytes:
    """Return nonce + ciphertext + tag.

    Raises ValueError if the UTF-8 encoded message is longer than MAX_PLAINTEXT.
    """
    _check_key(key)
    data = plaintext.encode("utf-8")
    if len(data) > MAX_PLAINTEXT:
        raise ValueError(f"message is {len(data)} bytes in UTF-8; max is {MAX_PLAINTEXT}")
    nonce = os.urandom(NONCE_BYTES)
    aad = length_aad(NONCE_BYTES + len(data) + TAG_BYTES)
    return nonce + AESGCM(key).encrypt(nonce, data, aad)


def decrypt(blob: bytes, key: bytes) -> str:
    """Reverse encrypt(). Raises DecryptionError on a wrong key or any tampering."""
    _check_key(key)
    if not MIN_BODY <= len(blob) <= MAX_BODY:
        raise DecryptionError(f"blob is {len(blob)} bytes; must be {MIN_BODY}..{MAX_BODY}")
    nonce, ct = blob[:NONCE_BYTES], blob[NONCE_BYTES:]
    try:
        data = AESGCM(key).decrypt(nonce, ct, length_aad(len(blob)))
    except InvalidTag:
        raise DecryptionError("authentication failed (wrong key or corrupted message)") from None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise DecryptionError("authenticated message is not valid UTF-8") from None
