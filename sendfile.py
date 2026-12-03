"""Send an arbitrary file over the acoustic link with ARQ (Jacob, V2 transport).

    python sendfile.py photo.png --key key.bin --self-test out.png   # no hardware
    python sendfile.py photo.png --key key.bin [--device N]          # live (M4/OTA)
    python sendfile.py photo.png --key key.bin --phy auto ...        # V2 PHY: probe, then FEC

--phy picks the physical layer: "classic" (default, V1 on the wire), a named
profile such as "baseline" or "ultrasonic-fast-light", or "auto" to run the
channel probe first and use whatever it negotiates (recvfile.py must use the
same --phy auto).

Role-symmetric with recvfile.py: this side transmits the file's fragments, then
listens on the reverse channel for the receiver's ACK/NAK and resends only the
fragments still missing (selective repeat). The pipeline reuses the whole V1
stack unchanged (encrypt -> frame -> modulate); V2 only adds the fragment/ARQ
layer on top.

--self-test runs the complete transfer through the real FSK modem in-process
with no microphone, so the plumbing (key, file I/O, fragmentation, reassembly,
ARQ) is verifiable without hardware. Live over-the-air transfer is validated at
milestone M4 (two machines, mic + speaker, with FEC and the PAKE session key).
"""

import argparse
import sys

from common import ACK_TIMEOUT_SECONDS, ARQ_MAX_ROUNDS, DecryptionError, FramingError, TransportError
from crypto import key_fingerprint, load_key
import phy
import probe
import transport


def _live_send(data: bytes, key: bytes, device, profile=None, verbose=True) -> bool:
    """Transmit the file and run the ARQ loop over real audio. Returns True on
    confirmed delivery. (Experimental: OTA validation is M4.)"""
    sender = transport.ArqSender(data, key)
    if verbose:
        print("[warning] live audio transfer is experimental and unvalidated OTA (M4)",
              file=sys.stderr)
        print(f"sending msg {sender.msg_id:08x}: {len(data)} bytes in {sender.total} fragments")
    for round_no in range(ARQ_MAX_ROUNDS):
        burst = sender.outbound()
        if verbose:
            print(f"[round {round_no}] transmitting {len(burst)} fragment(s)")
        for frame in burst:
            transport.play_frame(frame, device=device, profile=profile)
        reply = transport.record_frame(ACK_TIMEOUT_SECONDS, device=device, profile=profile)
        try:
            sender.on_reply(reply or b"")
        except (FramingError, DecryptionError, TransportError):
            sender.on_reply(b"")
        if sender.done:
            if verbose:
                print("[done] receiver acknowledged every fragment")
            return True
    print("error: ARQ did not complete (no acknowledgement)", file=sys.stderr)
    return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Send a file over the acoustic link with ARQ.")
    ap.add_argument("file", help="path to the file to send")
    ap.add_argument("--key", help="path to key file (default: $FV_KEY_PATH)")
    ap.add_argument("--device", type=int, default=None, help="sounddevice output device index")
    ap.add_argument("--self-test", metavar="OUT",
                    help="no hardware: run the full transfer through the modem in-process "
                         "and write the received bytes to OUT (must match the input)")
    ap.add_argument("--loss", type=float, default=0.0,
                    help="with --self-test, drop this fraction (0..1) of each burst to exercise ARQ")
    ap.add_argument("--phy", default="classic",
                    help='PHY profile: classic (default), baseline, e.g. ultrasonic-fast-light, '
                         'or auto to negotiate with the channel probe')
    args = ap.parse_args(argv)

    if args.phy != "auto":
        try:
            phy.parse_profile(args.phy)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1

    try:
        key = load_key(args.key)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"key {key_fingerprint(key)}")

    try:
        with open(args.file, "rb") as f:
            data = f.read()
    except OSError as e:
        print(f"error: {args.file}: {e}", file=sys.stderr)
        return 1

    total = transport.fragment_count(len(data))
    print(f"file {args.file}: {len(data)} bytes -> {total} fragment(s)")

    profile = _choose_profile(args.phy, key, args.device, live=not args.self_test)

    if args.self_test:
        try:
            received = transport.transfer_loopback(data, key, loss=args.loss, profile=profile)
        except TransportError as e:
            print(f"error: self-test transfer failed: {e}", file=sys.stderr)
            return 1
        if received != data:
            print("error: self-test round-trip mismatch", file=sys.stderr)
            return 1
        try:
            with open(args.self_test, "wb") as f:
                f.write(received)
        except OSError as e:
            print(f"error: {args.self_test}: {e}", file=sys.stderr)
            return 1
        print(f"[self-test ok] {len(received)} bytes round-tripped through the modem "
              f"(loss={args.loss}) -> {args.self_test}")
        return 0

    return 0 if _live_send(data, key, args.device, profile) else 1


def _choose_profile(name: str, key: bytes, device, live: bool):
    """None for classic (the unchanged V1 path), else the PhyProfile to use."""
    if name == "classic":
        return None
    if name != "auto":
        profile = phy.parse_profile(name)
    elif live:
        print("[probe] sounding the channel")
        profile = probe.live_initiate(key, device=device)
    else:
        profile, _ = probe.negotiate(key, lambda x: x, lambda x: x)
    print(f"phy {phy.profile_name(profile)} ({profile.net_bit_rate:.0f} bit/s net)")
    return profile


if __name__ == "__main__":
    sys.exit(main())
