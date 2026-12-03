# Frequency-Vibrations

Send short encrypted text messages between two computers using only sound. The sender encrypts the text with AES-256-GCM under a pre-shared 256-bit key, frames it, and plays it as two-tone FSK. The receiver listens, finds the preamble, demodulates, checks the frame, decrypts, and prints the text.

```
send.py:    encrypt → frame → modulate → WAV / speaker
receive.py: mic / WAV → demodulate → deframe → decrypt → print
```

The full design, interfaces and task split are in [`Encrypted Audio Text Transmission Team Task Plan.md`](Encrypted%20Audio%20Text%20Transmission%20Team%20Task%20Plan.md).

**V2 is in progress** — the one-shot text channel above is now "classic mode", and a transport layer adds **encrypted file transfer with loss recovery** (fragmentation, reassembly, selective-repeat ARQ over a reverse audio channel). See the [V2 plan](Encrypted%20Audio%20Text%20Transmission%20V2%20Team%20Task%20Plan.md) and [V2: encrypted file transfer](#v2-encrypted-file-transfer-fragmentation--arq) below. **If you are a teammate about to start V2 work, read [Heads-up for teammates](#heads-up-for-teammates-v2-transport) first** — some shared pieces (`common.py`, a new `aead.py`) now exist that your role builds against.

## Install

Python 3.10 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest          # all tests, including the WAV loopback; run before any hardware test
```

## Key setup

```bash
python keygen.py          # writes key.bin (32 random bytes, mode 600) and prints a fingerprint
python keygen.py --hex    # writes key.hex (64 hex characters) for pasting between terminals
```

Copy the key to the other computer by USB stick, or paste a hex key between terminals you control. Never send it over audio or a chat app, and never commit it. Both `send.py` and `receive.py` print the key fingerprint (e.g. `16e4-c703`); check that it matches on both computers. Instead of `--key`, you can set `FV_KEY_PATH=/path/to/key.bin`.

## Sending

```bash
python send.py "hello" --key key.bin --out msg.wav          # write a WAV
python send.py "hello" --key key.bin --play [--device N]    # play through the speaker
```

The sender prints the message and frame sizes, the audio length and the key fingerprint. Messages can be up to 484 UTF-8 bytes. A bad key or an oversized message prints one `error:` line and exits 1.

## Receiving

```bash
python receive.py --key key.bin [--device N]                        # live: listen continuously
python receive.py --key key.bin --record-seconds 15 [--save-recordings]   # push-to-listen
python receive.py --key key.bin --record-seconds 15 --save-recordings --recording-name quick-brown-fox-jumped
python receive.py --key key.bin --from-wav msg.wav                  # decode a WAV offline
```

- **Live mode:** the receiver measures the room noise for one second, then opens an energy gate at about 3× that level. It records until 1 s of silence or until `MAX_FRAME_SECONDS + 2` (about 43.5 s), then decodes. Ctrl-C prints a tally of successes and failures.
- **Push-to-listen** records a fixed window (default 15 s, capped at about 43.5 s), then decodes it. 15 s fits messages up to about 140 bytes; the 484-byte maximum needs about 42 s. `--save-recordings` also writes the recording to `recordings/`, so a failed attempt can be replayed with `--from-wav`. Add `--recording-name quick-brown-fox` to label a saved recording; a timestamp is appended to prevent overwriting earlier tests. Use the same label in the sender's `--out` filename to keep a test pair together.
- **Output:** each decoded message prints with a timestamp. Non-printable characters (newlines, tabs, terminal escape codes) are replaced with `�`, so a message cannot rewrite your terminal.
- **Failures** print exactly one line, never the garbled bytes:

| Line | Meaning |
| --- | --- |
| `[discarded: no signal decoded]` | No preamble found, or the recording ended before the frame did |
| `[discarded: corrupted header]` | Bad header CRC or a length outside 28..512 |
| `[discarded: failed authentication]` | Wrong key, or the message was altered in transit |

## V2: password sessions and file transfer

V2 turns the one-way link into a two-way session over one speaker and mic per
computer. Both operators agree on a short password; no key file is copied.

```
initiator (sendfile.py / send.py --password)      responder (recvfile.py / receive.py --password)
  PAKE handshake, 3 messages at the baseline  ◀──▶  same password -> same fresh session key
  channel probe (one segment per tone pair/rate) ─▶ measures, picks the profile
                                              ◀──  authenticated probe reply
  fragments (FEC + FSK at that profile)       ───▶ reassemble in any order
                                              ◀──  ACK, or NAK naming the missing fragments
```

```bash
python keygen.py --password                                # prints e.g. k7qm-2x9d-4fpa-mzt3; share it in person
python recvfile.py --out photo.png --password              # start the receiver first
python sendfile.py photo.png --password                    # then send (both prompt for the password)
python receive.py --password  /  python send.py "hi" --password   # same flow for one text message
```

- `--key key.bin` instead of `--password` skips the handshake (pre-shared key).
- `--phy auto` (default) negotiates with the probe; a fixed profile (`classic`,
  `baseline`, `ultrasonic-fast-light`, …) skips it. Both sides must match.
- `$FV_PASSWORD` supplies the password non-interactively (scripts, tests).
- **No hardware:** `python sendfile.py photo.png --password --self-test out.png [--loss 0.3]`
  runs both ends in-process through the real modem and the same session code.

The live protocol is `session.py`. Turns end on silence (3 s); each side listens
on its negotiated profile and on the baseline, and replies in whichever profile
it last heard, so a lost probe reply can't strand the two ends. Each fragment
carries up to 475 bytes; one session handles files up to ~1.75 MB.

> **Over the air is not yet validated (M4).** Every protocol path, including
> lost handshake, probe, reply and ACK messages, is tested in loopback
> (`tests/test_session.py`, `tests/test_cli_v2.py`); `AudioLink`'s sounddevice
> plumbing and the probe thresholds still need a two-machine run.

## Heads-up for teammates (V2 transport)

Role 3 (transport) has landed the Step 0 **frame-type field + fragment header** and the transport layer. Before you start your V2 work:

- **`common.py` has new, purely additive constants** — a `FrameType` enum, the transport-header sizes, `FRAGMENT_PAYLOAD_BYTES`, `MAX_FRAGMENTS`, the ARQ tuning values, and `TransportError`/`ReassemblyError`. **Nothing V1 changed.** Import the new names; never copy a number into your own file.
- **The frame-type field (`common.FrameType`) reserves values for everyone:**
  - **Role 1 (Gavin):** send PAKE handshake messages as `CONTROL_HANDSHAKE` frames.
  - **Role 2 (Julia):** use `CONTROL_PROBE` / `CONTROL_PROBE_REPLY` for the channel probe.
  - These values are *proposed* — if you want them changed, say so at Step 0 and change them in this one place **before** you build against them.
- **Binary crypto is in a new `aead.py`, not `crypto.py`.** `encrypt_bytes` / `decrypt_bytes` are the bytes-in/out AES-256-GCM used per fragment. **Role 1: keep editing `crypto.py` freely** for PAKE/HKDF — transport does not touch it, so no merge conflict. Once you derive a session key it flows into both `aead` and `crypto` as the `key: bytes` argument; nothing else changes. We can fold `aead.py` into `crypto.py` after both branches merge if you'd prefer one home.
- **Confirm the fragment budget, Role 2:** a fragment carries ≤ 475 payload bytes (`MAX_PLAINTEXT` 484 − the 9-byte transport header). FEC sits *between framing and modulation*, so it shouldn't shrink this byte budget — but confirm before relying on it, since the fragment header is "confirmed by Role 2 once FEC overhead is accounted for" per the plan.
- **New files only — no collisions with your work:** `transport.py`, `aead.py`, `sendfile.py`, `recvfile.py`, `tests/test_transport.py`. V1 `send.py` / `receive.py` (classic mode) are untouched, so Role 1's handshake edits to them won't conflict. Classic mode stays available for Role 4's detector comparison and the simplest demo.

### Role 1: PAKE session keys

`crypto.py` provides a SPAKE2-based password-authenticated exchange plus
HKDF-SHA-256 session-key derivation:

```python
initiator = begin_pake(password)
initiator_message = initiator.start()

responder = respond_pake(password, initiator_message)
responder_message = responder.start()

initiator_result = initiator.finish(responder_message)
responder_result = responder.finish(initiator_message)

initiator.verify_confirmation(responder_result.confirmation)
responder.verify_confirmation(initiator_result.confirmation)
```

Each call produces a fresh 32-byte session key. Wrong passwords or mismatched
handshake transcripts fail the confirmation step and must prevent the data
phase. Each side's confirmation is labelled with its role, so echoing a peer's
own confirmation back fails, and the confirmation MAC key is separate from the
session key. The key is passed directly to `aead.encrypt_bytes` and
`aead.decrypt_bytes`; it is not persisted or printed. `session.py` carries the
messages over audio (wire format: `HandshakeStep` in `common.py`).

### Role 2: PHY — FEC, interleaving, adaptive modulation

New modules, with V1 `modem.py`/`demod.py` left untouched: `fec.py`
(Reed–Solomon via `reedsolo` + byte interleaving), `phy.py` (FSK at any
negotiated profile) and `probe.py` (channel probe + negotiation).
`CLASSIC_PROFILE` produces the same samples as `modem.modulate`, so classic
mode and `reference.wav` don't change.

```python
import phy, probe
from common import BASELINE_PROFILE

agreed, _ = probe.negotiate(session_key, forward, reverse)   # or probe.live_initiate / live_respond
samples = phy.modulate(frame_bytes, agreed)                   # FEC-encode + interleave + FSK
frame_bytes = phy.demodulate(samples, agreed)                 # raises FecError (a FramingError)
```

- **Profiles** (`common.py`): tone pair (audible 2000/3000 Hz, or near-ultrasonic
  17000/19000 Hz to match `detection_eval/bands.py`) × symbol rate (10 ms or
  5 ms) × FEC (`NONE`, `LIGHT` = RS(72,64), `STRONG` = RS(48,32)). The handshake
  and probe always run at `BASELINE_PROFILE` (audible, 10 ms, STRONG).
- **FEC layout:** the 4-byte header gets its own RS codeword (decoded first to
  learn the body length); the body is split into ≤64/32-byte blocks that are
  RS-encoded and interleaved byte by byte, so a burst is spread across all
  blocks. A full frame at STRONG survives ~128 consecutive bad bytes (~10 s of
  noise at 100 bit/s). FEC adds air time only: the 475-byte fragment budget
  is unchanged.
- **Probe:** an authenticated `CONTROL_PROBE` frame followed by one known
  segment per tone pair × rate. The responder measures bit errors, tone contrast
  and noise floor, picks the fastest usable setting (quieter pair breaks ties),
  and answers with an authenticated `CONTROL_PROBE_REPLY`. In simulation:
  clean → `ultrasonic-fast-light`; −8 dB → fast + STRONG; ultrasonic filtered
  out → `audible-fast-light`; −16 dB or worse → baseline.
- **CLIs:** `sendfile.py`/`recvfile.py --phy auto|classic|baseline|<name>`
  (default `classic`). `--phy auto --self-test` negotiates and transfers in-process.
- **Thresholds** in `probe.py` (`CLEAN_CONTRAST_DB`, `USABLE_CONTRAST_DB`,
  `USABLE_BER`) come from simulation; retune them from the M4 runs.

## Agreed constants (`common.py`)

| Constant | Value |
| --- | --- |
| Sample rate | 48000 Hz (switch everyone to 44100 if a device refuses 48k) |
| Bit 0 / bit 1 tones | 2000 Hz / 3000 Hz |
| Symbol duration | 10 ms (480 samples), 100 bits/s |
| Preamble | 16 alternating bits `0101…`, then sync byte `0x7E` |
| Bit / byte order | MSB first; multi-byte fields big-endian |
| Frame | length (2) + CRC-16/CCITT-FALSE of length (2, init 0xFFFF) + body |
| Body | nonce (12) + ciphertext + GCM tag (16); 28..512 bytes; length field authenticated as GCM `aad` |

The message `hi` gives a 34-byte frame, about 3 s of tones; a 100-character message takes about 11 s.

### V2 transport (`common.py`, additive — Role 3)

| Constant | Value | Why |
| --- | --- | --- |
| `FrameType` | `CONTROL_PROBE=0`, `CONTROL_PROBE_REPLY=1`, `CONTROL_HANDSHAKE=2`, `CONTROL_ACK=3`, `CONTROL_NAK=4`, `DATA_FRAGMENT=5` | First byte of the (encrypted) transport payload; routes a frame to the right handler |
| Transport header | `TYPE(1) + MSG_ID(4) + FRAG_INDEX(2) + FRAG_TOTAL(2)` = 9 bytes | Carried *inside* the encrypted fragment, so it is authenticated and hidden from the detector |
| `FRAGMENT_PAYLOAD_BYTES` | 475 | `MAX_PLAINTEXT` (484) − the 9-byte transport header |
| `MAX_FRAGMENTS` | 3768 | Bounded so one NAK's missing-fragment bitmap fits a single frame (~1.75 MB per session) |
| ARQ | `ARQ_MAX_ROUNDS=8`, `ACK_TIMEOUT_SECONDS=5.0`, `TURN_GAP_SECONDS=0.5` | Retransmit-round cap and half-duplex turn-taking timing |

Fragment body = `aead.encrypt_bytes( FrameType + MSG_ID + FRAG_INDEX + FRAG_TOTAL + PAYLOAD )`, then the V1 `frame()` and `modulate()` wrap it unchanged. Control frames (ACK/NAK) reuse the same envelope: the header already carries `MSG_ID` and `FRAG_TOTAL`, so an ACK needs no payload and a NAK carries only a missing-fragment bitmap.

## `reference.wav`

`reference.wav` is a fixed test signal that needs no key: `write_wav("reference.wav", modulate(frame(bytes(range(32)))))`. Decoding it must give `deframe(demodulate(read_wav("reference.wav"))) == bytes(range(32))`. `tests/test_demod.py` checks that the file still matches the current `modulate`; if you change the modulator on purpose, regenerate it with:

```bash
python -c "from modem import modulate, write_wav; from framing import frame; write_wav('reference.wav', modulate(frame(bytes(range(32)))))"
```

## Troubleshooting

- **Microphone permission (macOS):** the first run asks for permission for your terminal app (Terminal, iTerm, VS Code), not for the script. If nothing is ever heard, check System Settings → Privacy & Security → Microphone.
- **Wrong audio device:** list devices with `python -c "import sounddevice; print(sounddevice.query_devices())"` and pass `--device N` to `send.py` or `receive.py`.
- **Device refuses 48 kHz:** change `SAMPLE_RATE` in `common.py` to 44100 on both computers (team decision), and regenerate `reference.wav`. Phone recordings need converting first: `ffmpeg -i in.m4a -ac 1 -ar 48000 out.wav`.
- **Volume:** keep system volume at a fixed level (50%) for test runs so results are comparable.
- **Mic processing:** turn off OS noise suppression, automatic gain and echo cancellation before over-the-air tests, and turn them back on afterwards.

## Over-the-air results

Fill in pass/fail and the failure type (`no signal`, `header`, `auth`) for each run.

| Distance | 25% volume | 50% volume | 100% volume |
| --- | --- | --- | --- |
| 0.3 m | | | |
| 1 m | | | |
| 2 m | | | |

### Saved acoustic BER comparison

Sender WAVs in `recordings/` end in `S.wav`, and their matching receiver
captures end in `R.wav`. For example, the quick-brown-fox pair is
`recordings/quick_brown_foxS.wav` and `recordings/quick_brown_foxR.wav`. These local files are
ignored by Git because recordings may contain room audio. One
speaker-to-microphone comparison decoded both WAVs to the same 69-byte frame:
0 bit errors out of 552 bits (BER 0.000).

To repeat the comparison:

```powershell
python measure_ber.py --expected .\recordings\quick_brown_foxS.wav --recording .\recordings\quick_brown_foxR.wav
```

## Safety and privacy

Read this before the first audio test. None of it is hard to follow, but the hearing and key items are easy to get wrong.

- **Hearing:** never test with headphones or earbuds. 2–3 kHz is the range human hearing is most sensitive to, so the tones sound much louder than music at the same volume. Start at 25–50% system volume, keep 100% runs short, and don't stand right in front of the speaker.
- **Speakers:** don't loop full-volume tones for minutes at a time. A single message plays for at most `MAX_FRAME_SECONDS` (about 42 s).
- **Microphone permission** goes to the terminal app (Terminal, iTerm, VS Code), not the script, so anything you run there can record afterwards. Revoke it when you're done testing (macOS: System Settings → Privacy & Security → Microphone). Turn noise suppression and automatic gain back on after testing.
- **Recordings** made with `--save-recordings` contain whatever was said in the room. They stay out of git but not off your disk: delete `recordings/` when you're done.
- **Keys:** keep `key.bin`/`key.hex` outside iCloud, Dropbox, OneDrive and other synced folders. On a Mac with iCloud "Desktop & Documents" on, the Desktop and Documents folders count. `load_key` and `keygen` warn when they detect this. Move keys by USB stick, never through a chat app, and never commit one: anything pushed stays in git history even after it's deleted.
- **Known limitation:** someone who records a transmission can play it back later and it will decode again. Replay protection is out of scope for the proof of concept.
