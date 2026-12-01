# Encrypted Audio Text Transmission: V2 Team Task Plan

Dec 1, 2026

## Overview

v1 proved that two network-isolated computers can talk over sound, but only just: one-way, fixed-rate (100 bit/s), unauthenticated, capped at ~512 bytes, no recovery from loss. Proposal 2 commits the team to turning that into a channel robust enough to move real data, adaptive enough to hold up across conditions, authenticated without a USB stick, and matched by a detector that can actually catch it — then measuring all of it.

Four people can build this in parallel if they agree on the shared wire-format pieces first and meet at a loopback test before going over the air, the same way v1 did.

- **Role 1:** Crypto & key exchange (PAKE handshake, session keys)
- **Role 2:** PHY & coding (FEC, interleaving, adaptive modulation, channel negotiation)
- **Role 3:** Transport (fragmentation, reassembly, reverse channel, ARQ)
- **Role 4:** Detection & evaluation

## Step 0: agree on interfaces (all four, one sitting)

Extend `common.py` with the shared pieces every role needs, the same way v1 agreed constants and error classes up front:

- **Frame-type field**: a byte (or few bits) added to the frame header distinguishing `CONTROL_PROBE` / `CONTROL_PROBE_REPLY` / `CONTROL_HANDSHAKE` / `CONTROL_ACK` / `CONTROL_NAK` / `DATA_FRAGMENT`. Roles 1 and 2 both need to send non-data messages over the same link that Role 3 is building the transport for, so this is proposed by Role 3 and signed off by all.
- **Half-duplex turn-taking model**: how one machine switches between playing and listening, since the handshake, the probe/negotiation, and ARQ all need round trips on one speaker/mic pair. Proposed by Role 3.
- **Fragment header format**: message ID + fragment index + total count, above today's length+CRC header. Proposed by Role 3, confirmed by Role 2 once FEC/interleaving overhead is accounted for.
- **Negotiable parameter set**: the enumerated symbol rates, tone pairs (including a near-ultrasonic one), and FEC strength levels a session can negotiate to, plus the fixed safe baseline the handshake and probe run at before negotiation completes. Proposed by Role 2.
- **Backward-compatibility call**: whether v2 keeps a "classic" mode (today's fixed 2000/3000 Hz, no FEC, static key) for detector comparison and the simplest demo fallback, or fully supersedes v1.

## Role 1: Crypto & Key Exchange

*(continuation of the `crypto.py`/`keygen.py`/`send.py` area)*

- [ ] Implement a password-authenticated key exchange (SPAKE2 via the `spake2` package, or CPace) run as a short control-message exchange over the audio link, bootstrapped by a short password both operators already know
- [ ] Derive a fresh AES-256-GCM session key per session via HKDF from the shared secret; never persist it — each session gets a new key (forward secrecy), replacing one static `key.bin` used forever
- [ ] Confirm the design resists an in-room attacker who doesn't know the password: they can't complete the exchange or substitute their own key
- [ ] Update `keygen.py` so setup becomes "both operators agree on and enter a short password," while keeping the old static-key path available behind a flag so loopback tests and CI don't need two live operators
- [ ] Update `send.py`/`receive.py` to run the handshake first, then proceed with the derived session key exactly as v1 did
- [ ] Tests: wrong password fails cleanly with no key derived and no data phase entered; two sessions with the same password derive different keys; a captured handshake transcript replayed later can't be used to derive the session key; a MITM relay without the password can't complete it

**Depends on:** the frame-type field and turn-taking model from Role 3 (stub them until they land); runs at Role 2's fixed safe baseline, before any rate negotiation.

## Role 2: PHY & Coding — FEC, Interleaving, Adaptive Modulation

*(continuation of the `modem.py`/`demod.py` area)*

- [ ] Add forward error correction between framing and modulation (Reed–Solomon via `reedsolo`, or a simpler block/convolutional code) so dropped or flipped bits get corrected instead of destroying the frame
- [ ] Add interleaving: permute coded bits/symbols before modulation and de-permute after demodulation, so a burst of interference becomes scattered, correctable errors instead of one unrecoverable gap
- [ ] Support more than one symbol rate (today's 10 ms/100 bit/s plus faster options, down to the 5 ms/200 bit/s already clean in simulation) and more than one tone pair, including a quieter near-ultrasonic pair (~17–19 kHz)
- [ ] Implement a channel probe: a short known sequence at link start that the receiver measures (SNR/noise floor) and reports back on, so both ends agree on symbol rate, tone pair, and FEC strength for the session
- [ ] Tests: FEC round-trips bits under injected random and burst errors at several severities; each tone-pair/rate combination round-trips cleanly in simulation; negotiation picks the faster/quieter option on a clean channel and falls back to the safe baseline on a noisy one

**Depends on:** Role 3 for the reverse message carrying the probe report and the agreed frame-type byte for probe/negotiation messages.

## Role 3: Transport — Fragmentation, Reassembly, Reverse Channel, ARQ

*(the biggest architectural change: v1's tools are one-shot and one-directional)*

- [ ] Split arbitrary binary data — files and images, not just ≤484-byte text — into numbered fragments, each sized to fit one frame; add a fragment header (message ID, fragment index, total count) above the length+CRC header
- [ ] Reassemble the original bytes from fragments arriving in any order, and detect which are missing
- [ ] Build the reverse audio channel: the receiver acknowledges what it got; the sender resends only the missing fragments (selective repeat), not the whole message
- [ ] Build the half-duplex turn-taking logic a single speaker/mic pair needs once data flows both ways
- [ ] Define and own the frame-type field in `common.py` (see Step 0) — the first thing to land since Roles 1 and 2 build against it
- [ ] Tests: a multi-fragment file round-trips over WAV loopback with no loss; with simulated dropped fragments, ARQ recovers exactly the missing ones without resending the whole file; out-of-order and duplicate fragment delivery reassemble correctly; a message larger than v1's 512-byte limit transmits successfully

**Depends on:** nothing to start (fragmentation/reassembly and the frame-type field can be built and tested standalone); the full ARQ loop needs Role 2's modem/demod stable enough to test against.

## Role 4: Detection & Evaluation

*(the proposal's security-motivation paragraph plus its entire evaluation section)*

- [ ] Upgrade the detector from matching one known tone pattern to recognizing the general signature of this class of channel: sustained narrowband energy, FSK-like tone switching between a small set of frequencies, and activity in the near-ultrasonic range, against arbitrary input audio
- [ ] Measure the false-positive rate: run the detector against normal room audio, speech, and music and report how often it misfires, not just how well it catches real transmissions
- [ ] Build the evaluation campaign, extending `measure_ber.py`'s pattern:
  - [ ] Maximum reliable distance, and how throughput changes with distance and background noise
  - [ ] Largest file sent intact, and how FEC + ARQ behave together in a noisy room
  - [ ] Detector performance against the upgraded channel, compared directly between the original audible tones and the quieter near-ultrasonic band
- [ ] Build a labeled set of recordings (real transmissions at various settings, plus room-noise/speech/music negatives) to score the detector against, and a results table in the style of v1's BER table, extended with distance, file-size, and detector hit/false-positive columns

**Depends on:** a working end-to-end system from Roles 1–3 for the live-transmission side of evaluation — but the detector itself and the room-audio false-positive measurement can start immediately against v1's existing tones, before any v2 mode lands.

## Safety and privacy

Everything from the v1 plan still applies (hearing, speakers, microphone permission, recordings, keys). One addition for v2:

- **Near-ultrasonic tones**: quieter to adult ears, but can still be audible or uncomfortable to younger people and to pets. The same volume and duration guidance from v1 applies to this band too — don't assume "higher frequency" means "safe to run louder or longer."

## Milestones

| Milestone | Goal | Who |
| --- | --- | --- |
| M0 | Frame-type field, fragment header, negotiable parameter set, half-duplex model agreed | All |
| M1 | Each area passes its own tests in isolation | Each role, in parallel |
| M2 | Full integrated WAV loopback, no loss: handshake → negotiate → fragment → FEC-encode → modulate → demodulate → FEC-decode → reassemble → decrypt, for a file larger than v1's old 512-byte limit | All |
| M3 | Induced-loss loopback: ARQ recovers simulated dropped/corrupted fragments; FEC recovers injected burst/random bit errors | Roles 2, 3 |
| M4 | Over the air between two machines: handshake, negotiation, and a full file transfer at multiple distances/volumes; detector run live against it and against room audio | All |
| M5 | Full evaluation matrix, detector report, README/write-up update | Role 4 leads, all contribute results |

## Dependencies and scope

Agree Step 0 and merge the updated `common.py` before anyone branches, the same way v1 merged `common.py` and `framing.py` first. Roles 1 and 2 are blocked on Role 3's frame-type field and turn-taking model; both can stub them (a fake control-frame send/receive) and swap in the real transport once it lands. Role 4 is the least blocked and should start immediately against the existing v1 system so false-positive and baseline numbers exist before the new modes do.

Every item in the proposal is covered: FEC + interleaving and adaptive handshake/near-ultrasonic (Role 2), fragmentation/reassembly and the reverse-channel ARQ (Role 3), the PAKE key exchange (Role 1), and the upgraded detector plus the full evaluation campaign (Role 4). Out of scope unless the team decides otherwise at Step 0: multi-sender support, a GUI, true simultaneous full-duplex audio.
