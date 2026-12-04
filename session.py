"""V2 session layer: handshake -> probe -> file transfer over one half-duplex link.

This is where the four V2 roles meet on the live path:

    initiate(link, password)            respond(link, password)
      PAKE handshake      (Role 1)  <->   at BASELINE_PROFILE, 3 messages
      channel probe       (Role 2)  <->   picks the session's PhyProfile
    send_file(link, s, data)            receive_file(link, s)
      fragments + selective-repeat ARQ (Role 3), FEC + FSK at the profile (Role 2)

A Link is anything that can transmit samples and capture the next
transmission it hears:

    link.transmit(samples)              play (or deliver) one transmission
    link.capture(timeout) -> samples    the next transmission that *starts*
                                        within ``timeout`` s, or None

AudioLink does that with a speaker and one continuous microphone stream cut
into transmissions by an energy gate; LoopbackLink does it with queues, so the
exact same protocol code runs end to end in tests with no hardware.

Turn-taking is silence-based: a side has finished its turn once nothing new
starts for ``timing.end_of_turn`` seconds. The probe only measures the
initiator -> responder direction, so only that direction uses the negotiated
profile; everything the responder sends back (ACK/NAK) goes at
BASELINE_PROFILE, because the reverse path (the other machine's speaker) was
never measured. Every side listens on its session profile and on the
baseline, so a lost probe reply can't strand the two ends either.
"""

import collections
import getpass
import os
import queue
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from common import (
    ARQ_MAX_ROUNDS,
    BASELINE_PROFILE,
    DecryptionError,
    DemodulationError,
    FrameType,
    FramingError,
    HANDSHAKE_ATTEMPTS,
    HANDSHAKE_HEADER_BYTES,
    HandshakeStep,
    MIN_BODY,
    PhyProfile,
    SAMPLE_RATE,
    TURN_GAP_SECONDS,
    TransportError,
)
from crypto import PAKE_CONFIRMATION_BYTES, PakeError, begin_pake, respond_pake
from framing import deframe, frame
import phy
import probe
import transport

PASSWORD_ENV_VAR = "FV_PASSWORD"


# --------------------------------------------------------------------------- #
# Timing                                                                      #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Timing:
    end_of_turn: float      # silence that means the other side has finished its turn
    margin: float           # slack on every wait for a reply
    first_contact: float    # how long a waiting side listens for the first message

    @property
    def reply(self) -> float:
        """How long to wait for the other side to start answering."""
        return self.end_of_turn + self.margin


# Over the air: fragments are separated by ~1.5 s of silence (0.5 s tail +
# TURN_GAP_SECONDS + 0.5 s lead), so 3 s of quiet reliably means a turn ended.
AUDIO_TIMING = Timing(end_of_turn=3.0, margin=4.0, first_contact=300.0)
LOOPBACK_TIMING = Timing(end_of_turn=0.3, margin=1.2, first_contact=20.0)


# --------------------------------------------------------------------------- #
# Links                                                                       #
# --------------------------------------------------------------------------- #
class LoopbackLink:
    """One end of an in-memory link. ``channel(samples) -> samples | None``
    impairs what this end transmits (None = the transmission is lost)."""

    def __init__(self, inbox: queue.Queue, outbox: queue.Queue, channel=None, timing=LOOPBACK_TIMING):
        self.inbox, self.outbox = inbox, outbox
        self.channel = channel
        self.timing = timing

    @classmethod
    def pair(cls, forward=None, reverse=None, timing=LOOPBACK_TIMING):
        """(a, b): a's transmissions pass through ``forward`` to b, b's through ``reverse`` to a."""
        a_to_b, b_to_a = queue.Queue(), queue.Queue()
        return cls(b_to_a, a_to_b, forward, timing), cls(a_to_b, b_to_a, reverse, timing)

    def __enter__(self):  # so tests can stand it in for AudioLink
        return self

    def __exit__(self, *exc):
        pass

    def transmit(self, samples: np.ndarray) -> None:
        heard = samples if self.channel is None else self.channel(samples)
        if heard is not None:
            self.outbox.put(heard)

    def capture(self, timeout: float):
        """The next transmission, or None after ``timeout`` seconds of idle time.

        Over the air the timeouts cover silence; here they would also cover the
        other thread's demodulation, so a slow machine timed out where a fast
        one didn't (Windows run of the suite). Wall time during which the
        process was busy on the CPU is therefore not counted.
        """
        idle, wall, cpu = 0.0, time.monotonic(), time.process_time()
        while True:
            try:
                return self.inbox.get(timeout=min(0.05, max(timeout - idle, 0.001)))
            except queue.Empty:
                pass
            now_wall, now_cpu = time.monotonic(), time.process_time()
            idle += max(0.0, (now_wall - wall) - (now_cpu - cpu))
            wall, cpu = now_wall, now_cpu
            if idle >= timeout:
                return None


def rms(block: np.ndarray) -> float:
    return float(np.sqrt(np.mean(block ** 2))) if len(block) else 0.0


GATE_LOW_HZ = 1000  # every tone we send is >= 2000 Hz


def band_level(block: np.ndarray) -> float:
    """RMS of the block above GATE_LOW_HZ. Bumps, footsteps and speech rumble
    live below it (a handled laptop in the third live test was 76% < 500 Hz),
    so they can't open the gate or hold it open."""
    n = len(block)
    if not n:
        return 0.0
    window = np.hanning(n)  # without it a loud low tone leaks ~3% of its level upward
    spectrum = np.fft.rfft(block * window)
    spectrum[: int(np.ceil(GATE_LOW_HZ * n / SAMPLE_RATE))] = 0
    return float(np.sqrt(2 * np.sum(np.abs(spectrum) ** 2) / np.sum(window ** 2) / n))


def noise_floor(blocks, percentile: float = 20) -> float:
    """Room noise level from the quieter blocks of a calibration window.

    A plain average lets one keystroke or cough inflate it: in the first live
    test the Enter key pushed it from 0.006 to 0.014, the gate opened only at
    0.043, and a 0.04 reply was cut off after 4 s.
    """
    return float(np.percentile([band_level(b) for b in blocks], percentile))


def zero_gaps(samples: np.ndarray, level: float, min_run: int = 64, side: int = 240) -> int:
    """Runs of at least ``min_run`` exactly-zero samples with signal above
    ``level`` (rms) on both sides. The audio driver produces those when it
    zero-fills a lost buffer mid-transmission (seen on Windows: 480 zeros, one
    whole symbol at the baseline rate). Quiet room audio can also quantize to
    long zero runs, but not in the middle of a transmission."""
    x = np.asarray(samples, dtype=np.float64)
    zero = np.concatenate([[False], x == 0, [False]])
    edges = np.flatnonzero(np.diff(zero.astype(np.int8)))
    count = 0
    for start, stop in zip(edges[::2], edges[1::2]):
        if stop - start >= min_run:
            before, after = x[max(0, start - side):start], x[stop:stop + side]
            if len(before) and len(after) and min(rms(before), rms(after)) > level:
                count += 1
    return count


class Gate:
    """Cuts a continuous stream of blocks into transmissions by energy.

    feed(block) returns a finished transmission's samples (including a short
    pre-roll so the opening isn't clipped), or None while idle or mid-transmission.
    A transmission opens above ``threshold`` but stays open down to
    ``threshold * release``, so a signal hovering near the threshold isn't cut
    in pieces. Bursts with less than ``min_hot_seconds`` of signal are
    discarded as clicks.
    """

    def __init__(self, threshold: float, hang_seconds=0.8, max_seconds=75.0,
                 preroll_seconds=0.3, min_hot_seconds=0.15, release=0.6):
        self.threshold, self.release = threshold, release
        self.hang, self.max, self.min_hot = hang_seconds, max_seconds, min_hot_seconds
        self.preroll_seconds = preroll_seconds
        self.reset()

    def reset(self) -> None:
        self._ring = collections.deque()
        self._ring_s = 0.0
        self._working: list[np.ndarray] = []
        self._len_s = self._hot_s = self._quiet_s = 0.0

    @property
    def active(self) -> bool:
        return bool(self._working)

    def feed(self, block: np.ndarray):
        seconds = len(block) / SAMPLE_RATE
        level = band_level(block)
        hot = level > (self.threshold * self.release if self._working else self.threshold)

        if not self._working:
            if not hot:
                self._ring.append(block)
                self._ring_s += seconds
                while self._ring and self._ring_s - len(self._ring[0]) / SAMPLE_RATE >= self.preroll_seconds:
                    self._ring_s -= len(self._ring.popleft()) / SAMPLE_RATE
                return None
            self._working = list(self._ring) + [block]
            self._len_s, self._hot_s, self._quiet_s = self._ring_s + seconds, seconds, 0.0
            self._ring.clear()
            self._ring_s = 0.0
            return None

        self._working.append(block)
        self._len_s += seconds
        if hot:
            self._hot_s += seconds
            self._quiet_s = 0.0
        else:
            self._quiet_s += seconds
        if self._quiet_s >= self.hang or self._len_s >= self.max:
            samples, long_enough = np.concatenate(self._working), self._hot_s >= self.min_hot
            self.reset()
            return samples if long_enough else None
        return None


class AudioLink:
    """Speaker + one continuous microphone stream (use as a context manager).

    The mic is muted while we transmit, so a side never captures its own
    playback; capture() reads the stream through a Gate calibrated on the
    first second of room noise. Before transmitting, it waits until the
    channel has been quiet for QUIET_BEFORE_TALK seconds, so a side that
    gave up on a garbled reply can't start talking over the rest of it.
    """

    BLOCKSIZE = 1024
    GATE_MULTIPLIER = 3.0
    GATE_MIN_RMS = 1e-3
    QUIET_BEFORE_TALK = 0.5

    def __init__(self, device=None, timing=AUDIO_TIMING, gap_seconds=TURN_GAP_SECONDS, verbose=True,
                 save_dir=None):
        self.device, self.timing, self.gap, self.verbose = device, timing, gap_seconds, verbose
        self.save_dir = save_dir
        self._saved = 0
        self._q: "queue.Queue[np.ndarray]" = queue.Queue()
        self._muted = False
        self._stream = None
        self.gate = None
        self._overflows = 0

    def __enter__(self):
        import sounddevice as sd

        self._stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                      blocksize=self.BLOCKSIZE, device=self.device,
                                      callback=self._callback)
        self._stream.start()
        room = [self._q.get(timeout=2.0) for _ in range(int(SAMPLE_RATE / self.BLOCKSIZE))]
        floor = max(noise_floor(room), self.GATE_MIN_RMS)
        max_seconds = max(phy.max_frame_seconds(BASELINE_PROFILE), probe.probe_seconds()) + 5
        self.gate = Gate(floor * self.GATE_MULTIPLIER, max_seconds=max_seconds)
        if self.save_dir:
            os.makedirs(self.save_dir, exist_ok=True)
        self.log(f"[audio] noise floor rms={floor:.5f}, gate={self.gate.threshold:.5f}")
        return self

    def log(self, message: str) -> None:
        if self.verbose:
            print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)

    def __exit__(self, *exc):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def _callback(self, indata, frames, time_info, status):
        if status.input_overflow:
            self._overflows += 1
        if not self._muted:
            self._q.put(indata[:, 0].copy())

    def transmit(self, samples: np.ndarray) -> None:
        import sounddevice as sd

        self._wait_for_quiet()
        self.log(f"[transmit] {len(samples) / SAMPLE_RATE:.1f} s")
        self._muted = True
        try:
            sd.play(np.asarray(samples, dtype=np.float32), SAMPLE_RATE, device=self.device)
            sd.wait()
            time.sleep(self.gap)  # room echo dies down; the far end sees the turn end
        finally:
            while not self._q.empty():
                self._q.get_nowait()
            self.gate.reset()
            self._muted = False

    def _wait_for_quiet(self) -> None:
        """Listen before talk: return once QUIET_BEFORE_TALK seconds in a row
        stay under the gate threshold (or after gate.max seconds regardless)."""
        quiet, start = 0.0, time.monotonic()
        while quiet < self.QUIET_BEFORE_TALK and time.monotonic() - start < self.gate.max:
            try:
                block = self._q.get(timeout=0.1)
            except queue.Empty:
                continue
            seconds = len(block) / SAMPLE_RATE
            quiet = quiet + seconds if band_level(block) <= self.gate.threshold else 0.0
        waited = time.monotonic() - start
        if waited > self.QUIET_BEFORE_TALK + 0.25:
            self.log(f"[wait] channel busy; waited {waited:.1f} s for quiet")
        self.gate.reset()

    def capture(self, timeout: float):
        deadline = time.monotonic() + timeout
        while True:
            try:
                block = self._q.get(timeout=0.1)
            except queue.Empty:
                block = None
            if block is not None:
                samples = self.gate.feed(block)
                if samples is not None:
                    self._report(samples)
                    return samples
            if not self.gate.active and time.monotonic() >= deadline:
                return None

    def _report(self, samples: np.ndarray) -> None:
        peak, level = float(np.max(np.abs(samples))), float(np.sqrt(np.mean(samples ** 2)))
        note = f"[capture] {len(samples) / SAMPLE_RATE:.1f} s, rms={level:.4f}, peak={peak:.2f}"
        if peak >= 0.99:
            note += "  (CLIPPING: turn the sender's volume or this mic's input down)"
        gaps = zero_gaps(samples, self.gate.threshold)
        overflows, self._overflows = self._overflows, 0
        if gaps or overflows:
            note += f"  (AUDIO GLITCH: {overflows} input overflow(s), {gaps} zero-filled gap(s))"
        if self.save_dir:
            from modem import write_wav

            self._saved += 1
            path = os.path.join(self.save_dir, f"{self._saved:03d}-{time.strftime('%H%M%S')}.wav")
            write_wav(path, samples)
            note += f" -> {path}"
        self.log(note)


# --------------------------------------------------------------------------- #
# Frame I/O over a link                                                       #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Heard:
    frame: bytes | None             # None: something was heard but didn't decode
    profile: PhyProfile | None
    samples: np.ndarray             # the whole capture, so a later stage can re-read it


def send_frame(link, frame_bytes: bytes, profile: PhyProfile) -> None:
    link.transmit(phy.modulate(frame_bytes, profile))


def listen(link, timeout: float, profiles) -> Heard | None:
    """The next transmission decoded at any of ``profiles``; None on silence."""
    samples = link.capture(timeout)
    if samples is None:
        return None
    try:
        frame_bytes, profile = phy.demodulate_any(samples, profiles)
    except (DemodulationError, FramingError) as e:
        _log(link, f"  could not decode ({e})")
        return Heard(None, None, samples)
    _log(link, f"  decoded a {len(frame_bytes)}-byte frame at {phy.profile_name(profile)}")
    return Heard(frame_bytes, profile, samples)


def _log(link, message: str) -> None:
    log = getattr(link, "log", None)
    if log is not None:
        log(message)


# --------------------------------------------------------------------------- #
# Handshake frames                                                            #
# --------------------------------------------------------------------------- #
_HANDSHAKE = struct.Struct(">BBH")
assert _HANDSHAKE.size == HANDSHAKE_HEADER_BYTES


def handshake_frame(step: HandshakeStep, payload: bytes) -> bytes:
    body = _HANDSHAKE.pack(FrameType.CONTROL_HANDSHAKE, step, len(payload)) + payload
    return frame(body + bytes(max(0, MIN_BODY - len(body))))


def parse_handshake(frame_bytes: bytes) -> tuple[HandshakeStep, bytes]:
    """Raises FramingError (bad frame) or TransportError (not a handshake frame)."""
    body = deframe(frame_bytes)
    kind, step, length = _HANDSHAKE.unpack(body[:HANDSHAKE_HEADER_BYTES])
    if kind != FrameType.CONTROL_HANDSHAKE or HANDSHAKE_HEADER_BYTES + length > len(body):
        raise TransportError("not a handshake frame")
    try:
        step = HandshakeStep(step)
    except ValueError:
        raise TransportError(f"unknown handshake step {step}") from None
    return step, body[HANDSHAKE_HEADER_BYTES:HANDSHAKE_HEADER_BYTES + length]


def _try_handshake(heard: Heard | None):
    if heard is None or heard.frame is None:
        return None
    try:
        return parse_handshake(heard.frame)
    except (FramingError, TransportError):
        return None


def _authenticates(heard: Heard | None, key: bytes) -> bool:
    """Is this a transport frame (probe, data, ...) under ``key``?"""
    if heard is None or heard.frame is None:
        return False
    try:
        transport.parse_fragment(heard.frame, key)
    except (FramingError, DecryptionError, TransportError):
        return False
    return True


# --------------------------------------------------------------------------- #
# Session setup                                                               #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Session:
    key: bytes
    profile: PhyProfile

    @property
    def listen_profiles(self) -> list[PhyProfile]:
        return [self.profile] if self.profile == BASELINE_PROFILE else [self.profile, BASELINE_PROFILE]


class _Replay:
    """Wraps a link so a capture already taken can be read again by the next stage."""

    def __init__(self, link, samples):
        self._link, self._samples = link, samples
        self.timing = link.timing
        self.log = getattr(link, "log", None)

    def transmit(self, samples):
        self._link.transmit(samples)

    def capture(self, timeout):
        if self._samples is not None:
            samples, self._samples = self._samples, None
            return samples
        return self._link.capture(timeout)


def initiate(link, password: str | None = None, *, key: bytes | None = None,
             profile: PhyProfile | None = None) -> Session:
    """Initiator side of session setup.

    With ``password``, run the PAKE handshake for a fresh session key (or give
    a pre-shared ``key`` to skip it). With ``profile`` None, run the channel
    probe; otherwise both sides must pass the same fixed profile. Raises
    PakeError on a wrong password and TransportError if nobody answers.
    """
    if key is None:
        key = _initiator_handshake(link, password)
    if profile is not None:
        return Session(key, profile)
    probe_id, signal = probe.build_probe(key)
    link.transmit(signal)
    heard = listen(link, link.timing.reply, [BASELINE_PROFILE])
    if heard is not None and heard.frame is not None:
        try:
            return Session(key, probe.parse_reply(heard.frame, key, probe_id)[0])
        except (FramingError, DecryptionError, TransportError):
            pass
    return Session(key, BASELINE_PROFILE)


def respond(link, password: str | None = None, *, key: bytes | None = None,
            profile: PhyProfile | None = None):
    """Responder side of session setup; mirrors initiate().

    Returns (session, link). Use the returned link from here on: when the
    initiator's confirmation is lost but its next frame already proves it holds
    the key, that frame is kept and handed to the next stage.
    """
    if key is None:
        key, link = _responder_handshake(link, password)
    if profile is not None:
        return Session(key, profile), link
    samples = link.capture(link.timing.reply)
    if samples is None:
        return Session(key, BASELINE_PROFILE), link
    try:
        chosen, reply, _ = probe.respond(samples, key)
    except (DemodulationError, FramingError, DecryptionError, TransportError):
        return Session(key, BASELINE_PROFILE), _Replay(link, samples)  # not a probe: keep it
    send_frame(link, reply, BASELINE_PROFILE)
    return Session(key, chosen), link


def _initiator_handshake(link, password) -> bytes:
    _check_password(password)
    for attempt in range(1, HANDSHAKE_ATTEMPTS + 1):
        _log(link, f"[handshake] attempt {attempt}/{HANDSHAKE_ATTEMPTS}: sending our share")
        pake = begin_pake(password)
        send_frame(link, handshake_frame(HandshakeStep.INITIATOR_SHARE, pake.start()), BASELINE_PROFILE)
        reply = _try_handshake(listen(link, link.timing.reply, [BASELINE_PROFILE]))
        if reply is None or reply[0] != HandshakeStep.RESPONDER_SHARE:
            _log(link, "[handshake] no usable reply")
            continue  # lost or garbled: start over with a fresh session id
        payload = reply[1]
        share, their_confirmation = payload[:-PAKE_CONFIRMATION_BYTES], payload[-PAKE_CONFIRMATION_BYTES:]
        try:
            result = pake.finish(share)
            pake.verify_confirmation(their_confirmation)
        except PakeError:
            send_frame(link, handshake_frame(HandshakeStep.ABORT, b""), BASELINE_PROFILE)
            raise
        _log(link, "[handshake] password confirmed; sending our confirmation")
        send_frame(link, handshake_frame(HandshakeStep.INITIATOR_CONFIRM, result.confirmation),
                   BASELINE_PROFILE)
        return result.session_key
    raise TransportError("handshake: no answer from the other side")


def _responder_handshake(link, password):
    _check_password(password)
    pake = key = None
    waited, limit = 0.0, link.timing.first_contact
    while waited < limit:
        start = time.monotonic()
        heard = listen(link, link.timing.reply if key else limit - waited, [BASELINE_PROFILE])
        waited += time.monotonic() - start
        if heard is None:
            if key is not None:
                limit = min(limit, waited + HANDSHAKE_ATTEMPTS * link.timing.reply)
            continue
        message = _try_handshake(heard)
        if message is not None:
            step, payload = message
            if step == HandshakeStep.INITIATOR_SHARE:
                _log(link, "[handshake] got the sender's share; replying")
                pake = respond_pake(password, payload)      # (re)start on every new share
                share = pake.start()
                result = pake.finish(payload)
                key = result.session_key
                send_frame(link, handshake_frame(HandshakeStep.RESPONDER_SHARE, share + result.confirmation),
                           BASELINE_PROFILE)
                limit = waited + HANDSHAKE_ATTEMPTS * link.timing.reply
            elif step == HandshakeStep.INITIATOR_CONFIRM and pake is not None:
                pake.verify_confirmation(payload)           # PakeError on a wrong password
                _log(link, "[handshake] password confirmed")
                return key, link
            elif step == HandshakeStep.ABORT and pake is not None:
                raise PakeError("the other side rejected the handshake (wrong password?)")
        elif heard.frame is not None and key is None:
            _log(link, "[handshake] heard a frame, but not the sender's share")
        elif key is not None and _authenticates(heard, key):
            # Confirmation lost, but this frame is MACed under the session key,
            # which only a holder of the password could produce.
            return key, _Replay(link, heard.samples)
    raise TransportError("handshake: no valid handshake heard")


def _check_password(password) -> None:
    if not password:
        raise ValueError("a password is required for the handshake")


def read_password(prompt: str = "session password: ") -> str:
    """$FV_PASSWORD if set (scripts, tests), else ask without echoing."""
    return os.environ.get(PASSWORD_ENV_VAR) or getpass.getpass(prompt)


# --------------------------------------------------------------------------- #
# File transfer                                                               #
# --------------------------------------------------------------------------- #
def send_file(link, session: Session, data: bytes, log=None) -> bool:
    """Send ``data`` with selective-repeat ARQ. True once the receiver ACKs."""
    log = log or (lambda msg: None)
    sender = transport.ArqSender(data, session.key)
    log(f"sending {len(data)} bytes in {sender.total} fragment(s) at {phy.profile_name(session.profile)}")
    for round_no in range(ARQ_MAX_ROUNDS):
        burst = sender.outbound()
        log(f"[round {round_no}] transmitting {len(burst)} fragment(s)")
        for f in burst:
            send_frame(link, f, session.profile)
        heard = listen(link, link.timing.reply, session.listen_profiles)
        sender.on_reply(heard.frame if heard is not None and heard.frame else b"")
        if sender.done:
            log("[done] receiver acknowledged every fragment")
            return True
    return False


def receive_file(link, session: Session, log=None, on_complete=None) -> bytes:
    """Receive one message, replying with ACK/NAK at the end of each sender turn.

    ``on_complete(data)`` runs the moment every fragment is in, before the
    wait for resends below, so the caller can save the file even if that wait
    is interrupted. Raises TransportError if nothing arrives within
    timing.first_contact.
    """
    log = log or (lambda msg: None)
    receiver = transport.ArqReceiver(session.key)
    timing = link.timing
    while True:
        heard = listen(link, timing.end_of_turn if receiver.msg_id is not None else timing.first_contact,
                       session.listen_profiles)
        if heard is not None:
            if heard.frame is not None and receiver.offer(heard.frame):
                log(f"[fragment] total={receiver.reasm.total} missing={len(receiver.reasm.missing())}")
            continue
        if receiver.msg_id is None:
            raise TransportError("no file arrived")
        send_frame(link, receiver.reply(), BASELINE_PROFILE)  # the sender's turn is over: answer
        if receiver.complete():
            break

    data = receiver.data()
    log(f"[done] received {len(data)} bytes")
    if on_complete is not None:
        on_complete(data)

    # The sender may have missed our ACK and resend. Answer only an actual
    # resent fragment of this message (never noise), a bounded number of times.
    for _ in range(ARQ_MAX_ROUNDS):
        heard = listen(link, timing.reply, session.listen_profiles)
        if heard is None:
            break
        if not _is_resend(heard, receiver):
            continue
        while listen(link, timing.end_of_turn, session.listen_profiles) is not None:
            pass
        log("[resend] the sender missed our ACK; acknowledging again")
        send_frame(link, receiver.reply(), BASELINE_PROFILE)
    return data


def _is_resend(heard: Heard, receiver: transport.ArqReceiver) -> bool:
    if heard.frame is None:
        return False
    try:
        frag = transport.parse_fragment(heard.frame, receiver.key)
    except (FramingError, DecryptionError, TransportError):
        return False
    return frag.frame_type == FrameType.DATA_FRAGMENT and frag.msg_id == receiver.msg_id


# --------------------------------------------------------------------------- #
# Whole session in-process (CLI --self-test and tests)                         #
# --------------------------------------------------------------------------- #
def loopback_transfer(data: bytes, *, password: str | None = None, key: bytes | None = None,
                      profile: PhyProfile | None = None, data_channel=None) -> tuple[bytes, Session]:
    """Run initiator and responder in two threads over a LoopbackLink pair.

    ``data_channel`` impairs the initiator's transmissions once setup is done
    (so loss exercises ARQ, not the handshake). Returns (received, initiator session).
    """
    a, b = LoopbackLink.pair()

    def responder():
        s, link = respond(b, password, key=key, profile=profile)
        return receive_file(link, s), s

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(responder)
        try:
            s = initiate(a, password, key=key, profile=profile)
            a.channel = data_channel
            sent = send_file(a, s, data)
        except BaseException:
            future.cancel()
            raise
        received, s_responder = future.result()
    if not sent:
        raise TransportError("ARQ did not complete")
    if s.key != s_responder.key:
        raise TransportError("the two sides derived different keys")
    return received, s
