#!/usr/bin/env python3
"""
evaluate.py -- Role 4 (Brett): the V2 evaluation campaign.

Extends measure_ber.py's pattern from "BER of one PHY" to the full set of
measurements the plan assigns Role 4:

  (A) PHY throughput vs noise      -- decode success + BER across symbol rates
                                      and SNRs (distance is MODELLED as SNR; real
                                      over-the-air distance numbers get filled in
                                      from recordings at milestone M4).
  (B) Detector vs the channel      -- detection rate across SNRs, compared
                                      directly between the audible and the
                                      near-ultrasonic band.
  (C) File transfer + ARQ          -- largest file reassembled intact over the
                                      real modem, and whether selective-repeat
                                      ARQ recovers a lossy / noisy link. Uses
                                      Jacob's transport layer (already in repo).

                                      The noise sweep runs each transfer without
                                      FEC (classic) and with Role 2's strong FEC
                                      (baseline profile).

What is NOT yet measurable, and is stubbed with a clear note rather than faked:
  * Physical distance/volume: simulated here as SNR. Re-run section (C)/(A)
    against real recordings for the over-the-air numbers.

Runtime note: a file transfer over the real FSK modem is slow (each ~475-byte
fragment is ~40 s of audio at 100 bit/s to modulate and demodulate), so the
file-transfer sizes default to small values; scale them with --max-file-bytes.

Usage
-----
    python detection_eval/evaluate.py                 # A + B (fast)
    python detection_eval/evaluate.py --files         # add C (slower)
    python detection_eval/evaluate.py --files --max-file-bytes 4096 \
        --out detection_eval/results/eval.json
"""

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common  # noqa: E402
import measure_ber  # noqa: E402  (reused for the PHY sweep)

import bands  # noqa: E402
import detector as D  # noqa: E402
import synth  # noqa: E402

SNR_SWEEP_DB = [None, 20, 15, 10, 5, 0]


# --------------------------------------------------------------------------- #
# (A) PHY throughput vs noise  (extends measure_ber)                          #
# --------------------------------------------------------------------------- #
def phy_throughput(trials=5, body_bytes=64, seed=2026):
    """Wrap measure_ber's sweep and add an effective-goodput column.

    goodput ~= bitrate * (decoded / trials): the raw bitrate discounted by how
    often a whole frame failed to decode -- a plain, honest proxy until FEC and
    real timing land.
    """
    rows = measure_ber.run_benchmark(trials=trials, body_bytes=body_bytes, seed=seed)
    out = []
    for r in rows:
        decoded_frac = r["decoded"] / r["trials"] if r["trials"] else 0.0
        ber = (r["bit_errors"] / r["compared_bits"]) if r["compared_bits"] else None
        out.append({
            "symbol_ms": r["duration_ms"],
            "bitrate_bps": r["bitrate"],
            "snr_db": r["snr_db"],
            "decoded": r["decoded"],
            "trials": r["trials"],
            "frame_success": decoded_frac,
            "ber": ber,
            "goodput_bps": round(r["bitrate"] * decoded_frac, 1),
        })
    return out


# --------------------------------------------------------------------------- #
# (B) Detector vs the channel: audible vs near-ultrasonic across SNR          #
# --------------------------------------------------------------------------- #
def detector_vs_snr(profile_names=("v1-audible", "near-ultrasonic"),
                    snrs=SNR_SWEEP_DB, trials=6, body_bytes=64, seed=2026,
                    cfg=None):
    cfg = cfg or D.DetectorConfig()
    rng = np.random.default_rng(seed)
    results = []
    for pname in profile_names:
        profile = bands.get_profile(pname)
        for snr in snrs:
            hits = 0
            scores = []
            for _ in range(trials):
                from framing import frame
                clean = synth.fsk_modulate(frame(rng.bytes(body_bytes)), profile)
                sig = clean if snr is None else synth.add_noise_at_snr(clean, snr, rng)
                res = D.detect(sig, cfg)
                hits += int(res.detected)
                scores.append(res.score)
            results.append({
                "profile": pname,
                "band": profile.band_label,
                "snr_db": snr,
                "trials": trials,
                "detections": hits,
                "detection_rate": hits / trials,
                "mean_score": round(float(np.mean(scores)), 3),
            })
    return results


# --------------------------------------------------------------------------- #
# (C) File transfer + ARQ (uses transport.py; needs a session key)            #
# --------------------------------------------------------------------------- #
def _transfer_with_stats(data, key, forward, reverse, max_rounds):
    """Like transport.run_transfer but also returns the ARQ round count."""
    import transport as T

    sender = T.ArqSender(data, key)
    receiver = T.ArqReceiver(key)
    for rnd in range(1, max_rounds + 1):
        for heard in forward(sender.outbound()):
            receiver.offer(heard)
        reply = receiver.reply()
        back = reverse([reply] if reply is not None else [])
        sender.on_reply(back[0] if back else b"")
        if sender.done:
            return receiver.data(), rnd, receiver.complete()
    return None, max_rounds, False


def _noisy_forward(snr_db, rng, profile):
    import phy
    from common import DemodulationError, FramingError

    def forward(frames):
        heard = []
        for f in frames:
            sig = phy.modulate(f, profile)
            if snr_db is not None:
                sig = synth.add_noise_at_snr(sig, snr_db, rng)
            try:
                heard.append(phy.demodulate(sig, profile))
            except (DemodulationError, FramingError):  # FecError is a FramingError
                pass
        return heard
    return forward


def file_transfer(max_file_bytes=2048, loss_levels=(0.0, 0.2, 0.4),
                  noise_snrs=(None, 0, -8, -12), seed=2026):
    """Measure largest-intact transfer and ARQ recovery over the real modem."""
    import transport as T

    key = os.urandom(common.KEY_BYTES)
    rng = np.random.default_rng(seed)
    results = {"largest_intact": None, "loss": [], "noise": [],
               "theoretical_max_bytes": common.MAX_FRAGMENTS * common.FRAGMENT_PAYLOAD_BYTES,
               "fec": "Reed-Solomon RS(48,32) + interleaving (baseline profile) vs none (classic)"}

    # Largest file reassembled intact over the lossless audio loopback.
    sizes = [s for s in (256, 512, 1024, 2048, 4096, 8192, 16384) if s <= max_file_bytes]
    if max_file_bytes not in sizes:
        sizes.append(max_file_bytes)
    largest = None
    for size in sorted(set(sizes)):
        data = rng.bytes(size)
        try:
            out = T.transfer_loopback(data, key, loss=0.0)
            ok = out == data
        except Exception as exc:  # TransportError or decode failure
            ok = False
            print(f"[files] {size} B: failed ({exc})", file=sys.stderr)
        if ok:
            largest = size
            results.setdefault("sizes_ok", []).append(
                {"bytes": size, "fragments": T.fragment_count(len(data))}
            )
    results["largest_intact"] = largest

    # ARQ under forward-loss (lossless audio, fragments dropped).
    probe = rng.bytes(min(2048, max_file_bytes))
    for loss in loss_levels:
        try:
            out, rounds, ok = _transfer_with_stats(
                probe, key,
                forward=(lambda fs, l=loss: T.through_audio(
                    [f for f in fs if rng.random() >= l])),
                reverse=T.through_audio,
                max_rounds=common.ARQ_MAX_ROUNDS,
            )
            recovered = ok and out == probe
        except Exception as exc:
            rounds, recovered = common.ARQ_MAX_ROUNDS, False
            print(f"[files] loss={loss}: {exc}", file=sys.stderr)
        results["loss"].append({"loss_fraction": loss, "rounds": rounds,
                                "recovered": recovered})

    # ARQ under acoustic noise (distance proxy), without and with FEC.
    from common import BASELINE_PROFILE, CLASSIC_PROFILE
    import phy
    for profile in (CLASSIC_PROFILE, BASELINE_PROFILE):
        for snr in noise_snrs:
            try:
                out, rounds, ok = _transfer_with_stats(
                    probe, key, forward=_noisy_forward(snr, rng, profile),
                    reverse=lambda fs, p=profile: T.through_audio(fs, p),
                    max_rounds=common.ARQ_MAX_ROUNDS)
                recovered = ok and out == probe
            except Exception as exc:
                rounds, recovered = common.ARQ_MAX_ROUNDS, False
                print(f"[files] snr={snr} {phy.profile_name(profile)}: {exc}", file=sys.stderr)
            results["noise"].append({"snr_db": snr, "phy": phy.profile_name(profile),
                                     "rounds": rounds, "recovered": recovered})

    return results


# --------------------------------------------------------------------------- #
# Reporting                                                                    #
# --------------------------------------------------------------------------- #
def _snr(v):
    return "clean" if v is None else f"{v} dB"


def format_report(report) -> str:
    out = ["# V2 evaluation campaign (Role 4)\n"]

    if "phy" in report:
        out.append("## (A) PHY throughput vs noise\n")
        out.append("| Symbol | Rate | SNR | Frame success | BER | Goodput |")
        out.append("|---:|---:|---|---:|---:|---:|")
        for r in report["phy"]:
            ber = "n/a" if r["ber"] is None else f"{r['ber']:.2e}"
            out.append(
                f"| {r['symbol_ms']} ms | {r['bitrate_bps']} bit/s | {_snr(r['snr_db'])} "
                f"| {r['decoded']}/{r['trials']} | {ber} | {r['goodput_bps']} bit/s |"
            )
        out.append("")

    if "detector" in report:
        out.append("## (B) Detector: audible vs near-ultrasonic across SNR\n")
        out.append("| Band | Profile | SNR | Detection rate | Mean score |")
        out.append("|---|---|---|---:|---:|")
        for r in report["detector"]:
            out.append(
                f"| {r['band']} | {r['profile']} | {_snr(r['snr_db'])} "
                f"| {r['detections']}/{r['trials']} ({r['detection_rate']*100:.0f}%) "
                f"| {r['mean_score']:.2f} |"
            )
        out.append("")

    if "files" in report:
        f = report["files"]
        out.append("## (C) File transfer + ARQ\n")
        out.append(f"- Largest file reassembled intact (audio loopback): "
                   f"**{f['largest_intact']} bytes**")
        out.append(f"- Theoretical ceiling (MAX_FRAGMENTS x payload): "
                   f"{f['theoretical_max_bytes']} bytes")
        out.append(f"- FEC: {f['fec']}")
        out.append("")
        out.append("| Forward loss | ARQ rounds | Recovered |")
        out.append("|---:|---:|---|")
        for r in f["loss"]:
            out.append(f"| {r['loss_fraction']*100:.0f}% | {r['rounds']} "
                       f"| {'yes' if r['recovered'] else 'NO'} |")
        out.append("")
        out.append("| Acoustic SNR | PHY | ARQ rounds | Recovered |")
        out.append("|---|---|---:|---|")
        for r in f["noise"]:
            out.append(f"| {_snr(r['snr_db'])} | {r.get('phy', 'classic')} | {r['rounds']} "
                       f"| {'yes' if r['recovered'] else 'NO'} |")
        out.append("")
    return "\n".join(out)


def run(args):
    report = {}
    if not args.files_only:
        report["phy"] = phy_throughput(trials=args.trials, body_bytes=args.body_bytes,
                                       seed=args.seed)
        report["detector"] = detector_vs_snr(trials=args.det_trials,
                                              body_bytes=args.body_bytes, seed=args.seed)
    if args.files or args.files_only:
        report["files"] = file_transfer(max_file_bytes=args.max_file_bytes, seed=args.seed)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", action="store_true", help="also run file transfer + ARQ (slower)")
    ap.add_argument("--files-only", action="store_true", help="run only section C")
    ap.add_argument("--trials", type=int, default=5, help="PHY trials per cell")
    ap.add_argument("--det-trials", type=int, default=6, help="detector trials per cell")
    ap.add_argument("--body-bytes", type=int, default=64)
    ap.add_argument("--max-file-bytes", type=int, default=2048,
                    help="largest file to attempt in section C (audio loopback is slow)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", help="write the full JSON report here")
    args = ap.parse_args(argv)

    report = run(args)
    print(format_report(report))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=2)
        print(f"JSON report: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
