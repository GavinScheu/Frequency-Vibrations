"""Send a file over the acoustic link (V2): handshake, channel probe, then ARQ.

    python sendfile.py photo.png --password                       # live; prompts for the password
    python sendfile.py photo.png --key key.bin                    # live; pre-shared key, no handshake
    python sendfile.py photo.png --password --self-test out.png   # no hardware

The other computer runs recvfile.py with the same credentials and --phy. This
side is the initiator: it starts the PAKE handshake (or skips it with --key),
sounds the channel, then sends the fragments and resends only what the receiver
reports missing. --phy auto (default) uses whatever the probe negotiates; a
fixed profile (classic, baseline, ultrasonic-fast-light, ...) skips the probe.

--self-test runs both ends in-process over a simulated link, through the real
modem and the exact session code the live path uses. --loss drops that
fraction of the data transmissions so ARQ has to recover.
"""

import argparse
import sys

import numpy as np

from common import DecryptionError, TransportError
from crypto import PakeError, key_fingerprint, load_key
import phy
import session


def add_session_args(ap: argparse.ArgumentParser) -> None:
    """Credential and PHY options shared by sendfile.py and recvfile.py."""
    ap.add_argument("--password", action="store_true",
                    help=f"run the PAKE handshake; prompts (or reads ${session.PASSWORD_ENV_VAR})")
    ap.add_argument("--key", help="pre-shared key file instead of a password (default: $FV_KEY_PATH)")
    ap.add_argument("--phy", default="auto",
                    help="auto (default: negotiate with the channel probe) or a fixed profile "
                         "such as classic, baseline, ultrasonic-fast-light")
    ap.add_argument("--device", type=int, default=None, help="sounddevice device index")
    ap.add_argument("--save-captures", metavar="DIR",
                    help="save every captured transmission as a WAV in DIR (debugging; contains room audio)")


def session_options(args):
    """(password, key, profile) from parsed args. Raises ValueError/OSError."""
    profile = None if args.phy == "auto" else phy.parse_profile(args.phy)
    if args.password:
        return session.read_password(), None, profile
    key = load_key(args.key)
    print(f"key {key_fingerprint(key)}")
    return None, key, profile


def _lossy(fraction: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    return lambda samples: None if rng.random() < fraction else samples


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Send a file over the acoustic link.")
    ap.add_argument("file", help="path to the file to send")
    add_session_args(ap)
    ap.add_argument("--self-test", metavar="OUT",
                    help="no hardware: run both ends in-process and write what arrived to OUT")
    ap.add_argument("--loss", type=float, default=0.0,
                    help="with --self-test, drop this fraction (0..1) of data transmissions")
    args = ap.parse_args(argv)

    try:
        password, key, profile = session_options(args)
        with open(args.file, "rb") as f:
            data = f.read()
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"file {args.file}: {len(data)} bytes")

    try:
        if args.self_test:
            received, s = session.loopback_transfer(
                data, password=password, key=key, profile=profile,
                data_channel=_lossy(args.loss) if args.loss > 0 else None)
            if received != data:
                print("error: self-test round-trip mismatch", file=sys.stderr)
                return 1
            with open(args.self_test, "wb") as f:
                f.write(received)
            print(f"phy {phy.profile_name(s.profile)}")
            print(f"[self-test ok] {len(received)} bytes round-tripped (loss={args.loss}) -> {args.self_test}")
            return 0

        with session.AudioLink(device=args.device, save_dir=args.save_captures) as link:
            s = session.initiate(link, password, key=key, profile=profile)
            print(f"phy {phy.profile_name(s.profile)} ({s.profile.net_bit_rate:.0f} bit/s net)")
            if not session.send_file(link, s, data, log=print):
                print("error: the receiver never acknowledged the whole file", file=sys.stderr)
                return 1
        return 0
    except PakeError:
        print("error: handshake failed (wrong password?)", file=sys.stderr)
    except (TransportError, DecryptionError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
    except KeyboardInterrupt:
        print("\n[stopped]", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
