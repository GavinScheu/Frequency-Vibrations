"""
bands.py -- Role 4 (Brett): tone-pair / symbol-rate profiles.

A single place that names the signalling "profiles" this project can use, so the
detector and the evaluation campaign agree on them and so the V2 near-ultrasonic
band slots in without editing either.

This is deliberately standalone: it restates the V1 numbers it needs from the
shared `common.py` (SAMPLE_RATE, F0/F1, SYMBOL_SECONDS, PREAMBLE_BITS, SYNC_BYTE)
rather than changing anything there. When Role 2 lands the real negotiable
parameter set in `common.py`, the only edit needed here is to point PROFILES at
it; nothing in the detector or evaluator changes.

A "profile" is one concrete PHY setting: a pair of FSK tones and a symbol
duration. V1 is binary FSK, so a profile carries exactly two tones; the
dataclass keeps a tuple so an M-ary extension later is not a rewrite.
"""

import os
import sys
from dataclasses import dataclass

# Standalone-friendly import of the repo's flat modules (works whether this file
# is run directly on the Pi or imported from the repo root).
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import (  # noqa: E402  (after the sys.path bootstrap)
    F0,
    F1,
    PREAMBLE_BITS,
    SAMPLE_RATE,
    SYMBOL_SECONDS,
    SYNC_BYTE,
)

# --------------------------------------------------------------------------- #
# Frequency regions. Nyquist at 48 kHz is 24 kHz, so the near-ultrasonic band  #
# the plan names (~17-19 kHz tones) is comfortably representable.              #
# --------------------------------------------------------------------------- #
NEAR_ULTRASONIC_LOW_HZ = 17000.0     # start of "near-ultrasonic" for detection
NEAR_ULTRASONIC_HIGH_HZ = 23000.0    # just under Nyquist at 48 kHz
AUDIBLE_CEILING_HZ = 17000.0         # anything below this is "audible" for labelling


@dataclass(frozen=True)
class Profile:
    """One concrete PHY configuration.

    name            short identifier used in filenames, manifests, and tables
    tones           the FSK tone frequencies in Hz (bit 0, bit 1, ...)
    symbol_seconds  symbol duration; bitrate = log2(len(tones)) / symbol_seconds
    """

    name: str
    tones: tuple
    symbol_seconds: float

    @property
    def bits_per_symbol(self) -> int:
        n = len(self.tones)
        return max(1, (n - 1).bit_length())

    @property
    def bitrate(self) -> float:
        return self.bits_per_symbol / self.symbol_seconds

    @property
    def samples_per_symbol(self) -> int:
        return round(SAMPLE_RATE * self.symbol_seconds)

    @property
    def is_near_ultrasonic(self) -> bool:
        return min(self.tones) >= NEAR_ULTRASONIC_LOW_HZ

    @property
    def band_label(self) -> str:
        return "near-ultrasonic" if self.is_near_ultrasonic else "audible"


# --------------------------------------------------------------------------- #
# The profiles. V1_AUDIBLE is the live system today and is derived straight    #
# from common.py so it can never drift from it. The rest mirror the V2 plan's  #
# "negotiable parameter set" (faster symbol rate, a near-ultrasonic pair) so   #
# the detector and evaluator can be exercised against them now, before Role 2  #
# implements negotiation.                                                      #
# --------------------------------------------------------------------------- #
V1_AUDIBLE = Profile("v1-audible", (float(F0), float(F1)), SYMBOL_SECONDS)
AUDIBLE_FAST = Profile("audible-fast", (float(F0), float(F1)), 0.005)
NEAR_ULTRASONIC = Profile("near-ultrasonic", (17000.0, 19000.0), SYMBOL_SECONDS)
NEAR_ULTRASONIC_FAST = Profile("near-ultrasonic-fast", (17000.0, 19000.0), 0.005)

PROFILES = {
    p.name: p
    for p in (V1_AUDIBLE, AUDIBLE_FAST, NEAR_ULTRASONIC, NEAR_ULTRASONIC_FAST)
}

# The one profile the live V1 system actually transmits, reused as the default
# "known good" positive everywhere.
DEFAULT_PROFILE = V1_AUDIBLE

# Preamble + sync are shared across all profiles (only the tones/rate change), so
# the detector's switching signature looks the same regardless of band.
PREAMBLE_SYNC_BITS = list(PREAMBLE_BITS) + [
    int(b) for b in format(SYNC_BYTE, "08b")
]


def get_profile(name: str) -> Profile:
    if name not in PROFILES:
        raise KeyError(
            f"unknown profile {name!r}; known: {', '.join(sorted(PROFILES))}"
        )
    return PROFILES[name]


def all_tone_frequencies() -> list:
    """Every tone frequency any known profile uses -- handy for a matched
    'known-tone' baseline detector to contrast with the signature detector."""
    freqs = set()
    for p in PROFILES.values():
        freqs.update(p.tones)
    return sorted(freqs)
