"""V2 channel probe and parameter negotiation (Role 2).

Runs once at link start, after the handshake and before any data, at
BASELINE_PROFILE:

    initiator                                       responder
    CONTROL_PROBE frame + sounding  ─────────────▶  measure every candidate,
    (one known segment per tone pair x rate)        choose a profile
                        ◀────────────────────────  CONTROL_PROBE_REPLY(profile, measurements)
    both use that profile for the rest of the session

The sounding follows the probe frame's audio directly: for every tone pair and
symbol rate in CANDIDATES, a short silence (the noise floor) and then preamble +
sync + PROBE_PATTERN at that setting, uncoded. The responder finds each segment
near its known offset, counts bit errors against the pattern, and measures tone
contrast (energy in the right tone's bin over energy in the other one). Both
control frames are ordinary AEAD transport fragments under the session key, so
nobody without the key can forge a reply to push the link onto a worse or
louder setting. Jamming can still force the baseline; nothing here stops that.
"""

import hashlib
import os
import struct
from dataclasses import dataclass

import numpy as np

from common import (
    BASELINE_PROFILE,
    DecryptionError,
    DemodulationError,
    FecLevel,
    FrameType,
    FramingError,
    MSG_ID_BYTES,
    PhyProfile,
    SAMPLE_RATE,
    SymbolRate,
    TonePair,
    TransportError,
)
import phy
import transport

# Every tone pair x rate is sounded, in this order. FEC is chosen afterwards
# from how clean each one measured.
CANDIDATES = [(t, r) for t in TonePair for r in SymbolRate]

# 32 fixed pseudo-random bytes; deterministic on every machine.
PROBE_PATTERN = hashlib.sha256(b"Frequency-Vibrations V2 channel probe").digest()
_PATTERN_BITS = np.unpackbits(np.frombuffer(PROBE_PATTERN, dtype=np.uint8))
PATTERN_BITS = len(_PATTERN_BITS)

GAP_SECONDS = 0.1               # silence before each segment: noise-floor window
SEARCH_SLACK_SECONDS = 0.05     # how far a segment may drift from its expected start

# Negotiation thresholds (tune from the M4 over-the-air runs).
CLEAN_CONTRAST_DB = 20.0        # error-free and this clean -> LIGHT FEC
USABLE_CONTRAST_DB = 10.0       # at least this clean ...
USABLE_BER = 0.02               # ... and at most this BER -> STRONG FEC

_GAP = round(SAMPLE_RATE * GAP_SECONDS)
_SLACK = round(SAMPLE_RATE * SEARCH_SLACK_SECONDS)


@dataclass(frozen=True)
class Measurement:
    tone_pair: TonePair
    rate: SymbolRate
    found: bool                 # the segment's preamble was located
    bit_errors: int             # of PATTERN_BITS
    contrast_db: float          # right-tone vs wrong-tone bin energy
    noise_dbfs: float           # RMS level of the silence before the segment

    @property
    def ber(self) -> float:
        return self.bit_errors / PATTERN_BITS


_MEASUREMENT = struct.Struct(">BBBHhh")  # tone, rate, found, errors, contrast*100, noise*100


# Each sounding segment: preamble + sync + the pattern, uncoded.
_SEGMENT_BITS = np.concatenate([phy._KNOWN_BITS, _PATTERN_BITS])


def _segment_samples(profile: PhyProfile) -> int:
    return len(_SEGMENT_BITS) * profile.samples_per_symbol


def _candidate(tone_pair, rate) -> PhyProfile:
    return PhyProfile(tone_pair, rate, FecLevel.NONE)


# --------------------------------------------------------------------------- #
# Initiator: build the probe                                                  #
# --------------------------------------------------------------------------- #
def build_probe(key: bytes, probe_id: int | None = None) -> tuple[int, np.ndarray]:
    """Return (probe_id, samples): the CONTROL_PROBE frame at the baseline,
    followed by one sounding segment per candidate."""
    if probe_id is None:
        probe_id = int.from_bytes(os.urandom(MSG_ID_BYTES), "big")
    listing = bytes(_candidate(t, r).code for t, r in CANDIDATES)
    frame = transport.build_fragment(FrameType.CONTROL_PROBE, probe_id, 0, 1, listing, key)

    parts = [phy.waveform(phy.frame_bits(frame, BASELINE_PROFILE), BASELINE_PROFILE)]
    for t, r in CANDIDATES:
        profile = _candidate(t, r)
        parts.append(np.zeros(_GAP))
        parts.append(phy.waveform(_SEGMENT_BITS, profile))
    return probe_id, phy.pad(np.concatenate(parts))


# --------------------------------------------------------------------------- #
# Responder: measure and choose                                               #
# --------------------------------------------------------------------------- #
def _measure(audio: np.ndarray, expected: int, profile: PhyProfile) -> tuple[Measurement, int]:
    """Measure one segment expected to start at sample ``expected``. Returns the
    measurement and where the next gap should begin."""
    length = _segment_samples(profile)
    gap = audio[max(0, expected - _GAP):expected]
    noise_dbfs = float(20 * np.log10(np.sqrt(np.mean(gap ** 2)) + 1e-12)) if len(gap) else -240.0
    try:
        start = phy.find_preamble(audio, profile, expected - _SLACK, expected + _SLACK + length)
        pattern_start = start + len(phy._KNOWN_BITS) * profile.samples_per_symbol
        e0, e1 = phy.SymbolReader(audio, pattern_start, phy.tones_for(profile)).energies(PATTERN_BITS)
    except DemodulationError:
        miss = Measurement(profile.tone_pair, profile.rate, False, PATTERN_BITS, 0.0, noise_dbfs)
        return miss, expected + length

    bits = (e1 > e0).astype(np.uint8)
    right = np.where(_PATTERN_BITS == 1, e1, e0) ** 2
    wrong = np.where(_PATTERN_BITS == 1, e0, e1) ** 2
    contrast = float(10 * np.log10(np.mean(right) / (np.mean(wrong) + 1e-12)))
    errors = int(np.count_nonzero(bits != _PATTERN_BITS))
    m = Measurement(profile.tone_pair, profile.rate, True, errors, contrast, noise_dbfs)
    return m, start + length


def measure(samples, key: bytes) -> tuple[int, list[Measurement]]:
    """Decode the probe frame at the baseline and measure every segment after it.

    Returns (probe_id, measurements). Raises DemodulationError/FramingError if
    the probe frame itself cannot be heard, or TransportError/DecryptionError if
    it is not a valid CONTROL_PROBE under ``key``.
    """
    audio = phy.as_audio(samples)
    rec = phy.receive(audio, BASELINE_PROFILE)
    frag = transport.parse_fragment(rec.frame, key)
    if frag.frame_type != FrameType.CONTROL_PROBE:
        raise TransportError(f"expected CONTROL_PROBE, got {frag.frame_type.name}")

    measurements, cursor = [], rec.end
    for code in frag.payload:
        try:
            profile = PhyProfile.from_code(code)
        except ValueError:
            raise TransportError(f"probe lists unknown candidate {code:#x}") from None
        m, cursor = _measure(audio, cursor + _GAP, profile)
        measurements.append(m)
    return frag.msg_id, measurements


def choose_profile(measurements: list[Measurement]) -> PhyProfile:
    """Fastest usable setting (net of FEC); quieter tone pair breaks ties.
    Falls back to BASELINE_PROFILE when nothing measured usable."""
    usable = []
    for m in measurements:
        if not m.found:
            continue
        if m.bit_errors == 0 and m.contrast_db >= CLEAN_CONTRAST_DB:
            level = FecLevel.LIGHT
        elif m.ber <= USABLE_BER and m.contrast_db >= USABLE_CONTRAST_DB:
            level = FecLevel.STRONG
        else:
            continue
        usable.append(PhyProfile(m.tone_pair, m.rate, level))
    if not usable:
        return BASELINE_PROFILE
    return max(usable, key=lambda p: (p.net_bit_rate, p.tone_pair == TonePair.NEAR_ULTRASONIC))


def build_reply(probe_id: int, profile: PhyProfile, measurements: list[Measurement], key: bytes) -> bytes:
    """CONTROL_PROBE_REPLY frame bytes: chosen profile code + every measurement."""
    payload = bytes([profile.code]) + b"".join(
        _MEASUREMENT.pack(
            m.tone_pair, m.rate, m.found, m.bit_errors,
            _clamp16(m.contrast_db * 100), _clamp16(m.noise_dbfs * 100),
        )
        for m in measurements
    )
    return transport.build_fragment(FrameType.CONTROL_PROBE_REPLY, probe_id, 0, 1, payload, key)


def _clamp16(x: float) -> int:
    return int(max(-32768, min(32767, round(x))))


def respond(samples, key: bytes) -> tuple[PhyProfile, bytes, list[Measurement]]:
    """Responder's whole turn: measure the probe, choose, and build the reply.
    Returns (chosen profile, reply frame bytes, measurements)."""
    probe_id, measurements = measure(samples, key)
    profile = choose_profile(measurements)
    return profile, build_reply(probe_id, profile, measurements, key), measurements


# --------------------------------------------------------------------------- #
# Initiator: read the reply                                                   #
# --------------------------------------------------------------------------- #
def parse_reply(frame: bytes, key: bytes, probe_id: int) -> tuple[PhyProfile, list[Measurement]]:
    """Raises FramingError/DecryptionError/TransportError for anything that is
    not a well-formed reply to this probe under ``key``."""
    frag = transport.parse_fragment(frame, key)
    if frag.frame_type != FrameType.CONTROL_PROBE_REPLY:
        raise TransportError(f"expected CONTROL_PROBE_REPLY, got {frag.frame_type.name}")
    if frag.msg_id != probe_id:
        raise TransportError("probe reply answers a different probe")
    body = frag.payload
    if not body or (len(body) - 1) % _MEASUREMENT.size:
        raise TransportError("malformed probe reply")
    try:
        profile = PhyProfile.from_code(body[0])
        measurements = [
            Measurement(TonePair(t), SymbolRate(r), bool(f), e, c / 100, n / 100)
            for t, r, f, e, c, n in _MEASUREMENT.iter_unpack(body[1:])
        ]
    except ValueError:
        raise TransportError("malformed probe reply") from None
    return profile, measurements


# --------------------------------------------------------------------------- #
# Both sides, for loopback and the live CLIs                                  #
# --------------------------------------------------------------------------- #
def negotiate(key: bytes, forward, reverse) -> tuple[PhyProfile, PhyProfile]:
    """Run the half-duplex probe exchange over sample channels.

    ``forward(samples) -> samples`` carries the initiator's probe to the
    responder; ``reverse`` carries the reply back. Returns (initiator profile,
    responder profile). They match unless the reply is lost, in which case the
    initiator stays at BASELINE_PROFILE; a responder should therefore listen with
    phy.demodulate_any([its choice, BASELINE_PROFILE]).
    """
    probe_id, signal = build_probe(key)
    try:
        chosen, reply, _ = respond(forward(signal), key)
    except (DemodulationError, FramingError, DecryptionError, TransportError):
        return BASELINE_PROFILE, BASELINE_PROFILE  # probe unheard: nobody switches
    try:
        heard = phy.demodulate(reverse(phy.modulate(reply, BASELINE_PROFILE)), BASELINE_PROFILE)
        agreed, _ = parse_reply(heard, key, probe_id)
    except (DemodulationError, FramingError, DecryptionError, TransportError):
        return BASELINE_PROFILE, chosen
    return agreed, chosen


# --------------------------------------------------------------------------- #
# Live audio (over the air; validated at M4, needs mic + speaker)             #
# --------------------------------------------------------------------------- #
RESPONDER_SLACK_SECONDS = 5.0   # responder keeps recording this long past the probe
MARGIN_SECONDS = 3.0            # initiator's extra wait beyond the reply itself


def probe_seconds() -> float:
    """Length of the probe transmission, for sizing the responder's capture."""
    return len(build_probe(bytes(32), 0)[1]) / SAMPLE_RATE


def reply_seconds() -> float:
    """Length of a reply transmission at the baseline (one measurement per candidate)."""
    dummy = [Measurement(t, r, False, 0, 0.0, 0.0) for t, r in CANDIDATES]
    reply = build_reply(0, BASELINE_PROFILE, dummy, bytes(32))
    return len(phy.modulate(reply, BASELINE_PROFILE)) / SAMPLE_RATE


def _record(seconds: float, device):
    import sounddevice as sd

    audio = sd.rec(int(SAMPLE_RATE * seconds), samplerate=SAMPLE_RATE,
                   channels=1, dtype="float32", device=device)
    sd.wait()
    return audio[:, 0]


def live_initiate(key: bytes, device=None) -> PhyProfile:
    """Play the probe, then listen for the reply. Returns the agreed profile, or
    BASELINE_PROFILE if no valid reply arrives."""
    import modem

    probe_id, signal = build_probe(key)
    modem.play(signal, device=device)
    try:
        wait = RESPONDER_SLACK_SECONDS + reply_seconds() + MARGIN_SECONDS
        heard = phy.demodulate(_record(wait, device), BASELINE_PROFILE)
        return parse_reply(heard, key, probe_id)[0]
    except (DemodulationError, FramingError, DecryptionError, TransportError):
        return BASELINE_PROFILE


def live_respond(key: bytes, device=None, listen_seconds: float | None = None) -> PhyProfile:
    """Record the probe (start this before the initiator plays), reply, and
    return the chosen profile. BASELINE_PROFILE if no valid probe was heard."""
    import modem

    seconds = listen_seconds if listen_seconds is not None else probe_seconds() + RESPONDER_SLACK_SECONDS
    try:
        chosen, reply, _ = respond(_record(seconds, device), key)
    except (DemodulationError, FramingError, DecryptionError, TransportError):
        return BASELINE_PROFILE
    modem.play(phy.modulate(reply, BASELINE_PROFILE), device=device)
    return chosen
