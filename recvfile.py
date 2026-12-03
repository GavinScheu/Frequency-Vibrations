"""Receive a file over the acoustic link with ARQ (Jacob, V2 transport).

    python recvfile.py --key key.bin --out photo.png [--device N]   # live (M4/OTA)
    python recvfile.py --key key.bin --out photo.png --phy auto     # answer the probe first

Role-symmetric with sendfile.py: this side listens for the message's fragments,
reassembles them in whatever order they arrive, and on each turn transmits an
ACK (when every fragment is in) or a NAK naming exactly the fragments still
missing, so the sender resends only those. The receive pipeline reuses the whole
V1 stack unchanged (demodulate -> deframe -> decrypt); V2 only adds the
reassembly/ARQ layer on top.

Live over-the-air receiving is validated at milestone M4 (two machines, mic +
speaker). The transport layer itself (fragmentation, reassembly, selective-repeat
ARQ, the reverse channel) is covered hardware-free by tests/test_transport.py.
"""

import argparse
import sys

from common import ReassemblyError
from crypto import key_fingerprint, load_key
import phy
import probe
import transport

CAPTURE_SECONDS = 2.0          # window for one fragment capture
IDLE_WINDOWS_END_BURST = 2     # this many silent windows means the sender's turn ended


def _live_recv(key: bytes, out_path: str, device, profile=None, verbose=True) -> bool:
    """Listen, reassemble, and drive the reverse channel over real audio. Returns
    True once the file is complete and written. (Experimental: OTA is M4.)"""
    receiver = transport.ArqReceiver(key)
    if verbose:
        print("[warning] live audio receive is experimental and unvalidated OTA (M4)",
              file=sys.stderr)
        print("[listening] Ctrl-C to stop")

    idle = 0
    while not receiver.complete():
        frame = transport.record_frame(CAPTURE_SECONDS, device=device, profile=profile)
        if frame is not None and receiver.offer(frame):
            idle = 0
            if verbose:
                missing = len(receiver.reasm.missing())
                print(f"[fragment] total={receiver.reasm.total} missing={missing}")
            continue
        # A silent window: the sender has likely yielded the turn, so reply.
        idle += 1
        if idle >= IDLE_WINDOWS_END_BURST and receiver.msg_id is not None:
            reply = receiver.reply()
            if reply is not None:
                transport.play_frame(reply, device=device, profile=profile)
            idle = 0

    try:
        with open(out_path, "wb") as f:
            f.write(receiver.data())
    except (OSError, ReassemblyError) as e:
        print(f"error: {out_path}: {e}", file=sys.stderr)
        return False
    if verbose:
        print(f"[done] wrote {out_path}")
    # Send a final ACK so the sender can stop resending.
    ack = receiver.reply()
    if ack is not None:
        transport.play_frame(ack, device=device, profile=profile)
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Receive a file over the acoustic link with ARQ.")
    ap.add_argument("--key", help="path to key file (default: $FV_KEY_PATH)")
    ap.add_argument("--out", required=True, help="path to write the received file to")
    ap.add_argument("--device", type=int, default=None, help="sounddevice input device index")
    ap.add_argument("--phy", default="classic",
                    help="PHY profile, matching sendfile.py: classic (default), a profile name, "
                         "or auto to answer the sender's channel probe")
    args = ap.parse_args(argv)

    try:
        key = load_key(args.key)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"key {key_fingerprint(key)}")

    try:
        if args.phy == "classic":
            profile = None
        elif args.phy == "auto":
            print("[probe] waiting for the sender's channel probe")
            profile = probe.live_respond(key, device=args.device)
        else:
            profile = phy.parse_profile(args.phy)
        if profile is not None:
            print(f"phy {phy.profile_name(profile)}")
        ok = _live_recv(key, args.out, args.device, profile)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[stopped]", file=sys.stderr)
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
