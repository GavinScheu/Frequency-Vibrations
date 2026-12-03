# detection_eval — Role 4 (Brett): Detection & Evaluation

Standalone feature package for the AirWhisper **V2** work. It implements Role 4
from *Encrypted Audio Text Transmission V2 Team Task Plan*: the upgraded
covert-channel detector, the false-positive measurement, the labeled corpus, and
the evaluation campaign.

## Why it's standalone

Everything lives in this one folder and **imports the shared V1 modules
read-only** (`common`, `modem`, `demod`, `framing`, `transport`). It changes
none of them, so it can't collide with Roles 1–3 building V2 in parallel, and it
drops in / out as a single feature. It adds **no new dependencies** beyond the
repo's own (`numpy`; `matplotlib` only for optional plots).

If you'd rather fold the detector into the live receiver later, that's a
deliberate follow-up — today it's kept apart on purpose.

## What maps to which duty

| Plan duty (Role 4 / Brett) | File |
|---|---|
| Upgrade detector to the general channel signature (narrowband / FSK switching / near-ultrasonic), on arbitrary audio | `detector.py`, `detect_cli.py` |
| Measure false-positive rate vs room audio / speech / music | `false_positives.py` |
| Labeled corpus: real transmissions at various settings + negatives | `corpus.py` |
| Evaluation campaign (extends `measure_ber.py`): distance/noise, throughput, largest file, FEC+ARQ, audible vs near-ultrasonic | `evaluate.py` |
| Results table in v1 BER style + distance / file-size / detector columns | `results_table.py` |
| Tone-pair / symbol-rate profiles (v1 + near-ultrasonic) | `bands.py` |
| Signal synthesis (negatives + pre-V2 ultrasonic positives) | `synth.py` |

## The detector in one paragraph

It is **content-blind**: no key, no decryption. It takes a mono 48 kHz signal,
runs a Hann-windowed STFT, and scores three independent signatures —
**sustained narrowband energy**, **FSK-like switching** between a small fixed
tone set at symbol-rate dwell times, and **sustained narrowband energy in the
~17–23 kHz band**. Each is a component score in `[0,1]`; the aggregate is
`max( sqrt(narrowband·switching), ultrasonic )`, so a single decision threshold
can be swept for an ROC. This is what separates a covert channel from music (a
sustained note is narrowband but doesn't *switch* at symbol rate) or speech
(broadband, not narrowband).

## Quick start

```bash
# From the repo root.
pip install -r requirements.txt

# 1. Detect on a single recording (the committed real v1 transmission)
python detection_eval/detect_cli.py reference.wav

# 2. Build the labeled corpus (synth negatives by default; see below for real)
python detection_eval/corpus.py --out detection_eval/corpus

# 3. False-positive / detection-rate analysis (+ optional ROC plot)
python detection_eval/false_positives.py --corpus detection_eval/corpus \
    --out detection_eval/results/fp.json --plot detection_eval/results/roc.png

# 4. Evaluation campaign (add --files for the file-transfer + ARQ section)
python detection_eval/evaluate.py --files --out detection_eval/results/eval.json

# 5. Fuse everything into the extended results table
python detection_eval/results_table.py --out detection_eval/results/REPORT.md
```

`detect_cli.py` also takes a folder (`--table`), a custom threshold
(`--threshold`), and a live microphone capture (`--listen 10`, needs
`sounddevice`).

## Using real recordings (for the actual report)

The synthesized negatives let the pipeline run anywhere, but the report should
score against genuine audio. Drop real recordings into sub-folders named by kind
and point the corpus builder at them:

```
my_recordings/negatives/speech/*.wav
my_recordings/negatives/music/*.wav
my_recordings/negatives/room/*.wav
```

```bash
python detection_eval/corpus.py --out detection_eval/corpus \
    --negatives-from my_recordings/negatives
```

All recordings must be **mono, 48 kHz, 16-bit PCM** (the project's fixed format).

## What is real now vs. waiting on Roles 1–3

- **Real now:** the detector; FP measurement; the PHY BER/throughput-vs-SNR
  sweep (via `measure_ber`); the audible-vs-near-ultrasonic detector comparison;
  and — because Jacob's `transport.py` is already in the repo — **real
  fragmentation, reassembly, and selective-repeat ARQ** (largest-file-intact and
  ARQ-under-loss/noise).
- **Modelled:** physical **distance is modelled as SNR**. Re-run sections (A)
  and (C) against over-the-air recordings at milestone **M4** for real distance
  numbers.
- **Waiting on Role 2:** **FEC** is not in `modem.py` yet, so "FEC + ARQ
  together" currently reports the ARQ half. The hook is marked in
  `evaluate.file_transfer`; once FEC lands, the noisy-carrier section measures
  the pair with no further changes here.
- **Near-ultrasonic positives** are synthesized by `synth.fsk_modulate` until
  Role 2's modem can transmit that band; they're marked `source=synth` in the
  manifest. Swap in real recordings the same way as negatives.

## Tests

```bash
pytest detection_eval/tests
```

The root `pytest.ini` scopes bare `pytest` to the V1 `tests/` folder, so give the
path explicitly. The detector test asserts it fires on the committed real
`reference.wav`, not just on synthetic signals.

## Outputs

`detection_eval/results/` holds generated JSON/Markdown/PNG. Corpus WAVs under
`detection_eval/corpus/` and the results folder are git-ignored (recordings can
contain room audio); the manifest and `REPORT.md` are safe to commit.
