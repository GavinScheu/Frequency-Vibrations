"""Receive a file over the acoustic link (V2): handshake, channel probe, then ARQ.

    python recvfile.py --out photo.png --password      # live; prompts for the password
    python recvfile.py --out photo.png --key key.bin   # live; pre-shared key, no handshake

Start this before the sender. This side is the responder: it answers the PAKE
handshake, measures the sender's channel probe and picks the profile, then
collects fragments in any order and, each time the sender's turn ends, replies
with an ACK or a NAK naming exactly the fragments still missing. Use the same
credentials and --phy as sendfile.py.
"""

import argparse
import sys

from common import DecryptionError, TransportError
from crypto import PakeError
import phy
import session
from sendfile import add_session_args, session_options


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Receive a file over the acoustic link.")
    ap.add_argument("--out", required=True, help="path to write the received file to")
    add_session_args(ap)
    args = ap.parse_args(argv)

    try:
        password, key, profile = session_options(args)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    saved = []

    def save(data: bytes) -> None:
        with open(args.out, "wb") as f:
            f.write(data)
        saved.append(len(data))
        print(f"[saved] {len(data)} bytes to {args.out}; answering any resend for a few seconds")

    try:
        with session.AudioLink(device=args.device, save_dir=args.save_captures) as link:
            print("[listening] waiting for the sender; Ctrl-C to stop")
            s, link = session.respond(link, password, key=key, profile=profile)
            print(f"phy {phy.profile_name(s.profile)}")
            session.receive_file(link, s, log=print, on_complete=save)
        return 0
    except PakeError:
        print("error: handshake failed (wrong password?)", file=sys.stderr)
    except (TransportError, DecryptionError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
    except KeyboardInterrupt:
        if saved:
            return 0  # the file was already written
        print("\n[stopped]", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
