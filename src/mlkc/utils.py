"""
Shared utility functions for the Camera Zoom-based Stencil Cipher system.

Reference:
    Anantharaman, G. & Ding, J. (2025). "A Camera Zoom-based Paper-Pencil Cipher
    Encryption Scheme atop Merkle-Hellman Knapsack Cryptosystem (Preliminary)."
    SIGMAA BIG MathFest 2025.
"""

import json
import math
import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Number theory helpers
# ---------------------------------------------------------------------------

def extended_gcd(a: int, b: int) -> tuple[int, int, int]:
    """Extended Euclidean Algorithm.

    Returns (gcd, x, y) such that a*x + b*y = gcd(a, b).
    """
    if a == 0:
        return b, 0, 1
    gcd, x1, y1 = extended_gcd(b % a, a)
    x = y1 - (b // a) * x1
    y = x1
    return gcd, x, y


def mod_inverse(r: int, q: int) -> int:
    """Compute the modular inverse of r modulo q using the Extended Euclidean Algorithm.

    Raises ValueError if r and q are not coprime.
    """
    gcd, x, _ = extended_gcd(r % q, q)
    if gcd != 1:
        raise ValueError(f"No modular inverse: gcd({r}, {q}) = {gcd} != 1")
    return x % q


def is_coprime(a: int, b: int) -> bool:
    """Check whether a and b are coprime."""
    return math.gcd(a, b) == 1


def next_prime_above(n: int) -> int:
    """Return the smallest prime strictly greater than n."""
    candidate = n + 1
    if candidate <= 2:
        return 2
    if candidate % 2 == 0:
        candidate += 1
    while not _is_prime(candidate):
        candidate += 2
    return candidate


def _is_prime(n: int) -> bool:
    """Simple primality test (trial division) — sufficient for key-gen sizes."""
    if n < 2:
        return False
    if n < 4:
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


# ---------------------------------------------------------------------------
# Text ↔ binary helpers
# ---------------------------------------------------------------------------

def text_to_bits(text: str, block_size: int = 8) -> list[int]:
    """Convert a string to a flat list of bits (MSB first per character).

    Each character is encoded in *block_size* bits (default 8 for ASCII).
    """
    bits: list[int] = []
    for ch in text:
        val = ord(ch)
        for shift in range(block_size - 1, -1, -1):
            bits.append((val >> shift) & 1)
    return bits


def bits_to_text(bits: list[int], block_size: int = 8) -> str:
    """Convert a flat list of bits back into a string."""
    chars: list[str] = []
    for i in range(0, len(bits), block_size):
        block = bits[i : i + block_size]
        val = 0
        for bit in block:
            val = (val << 1) | bit
        chars.append(chr(val))
    return "".join(chars)


# ---------------------------------------------------------------------------
# JSON I/O
# ---------------------------------------------------------------------------

def save_json(data: Any, filepath: str | Path) -> None:
    """Serialize *data* to a JSON file, converting numpy types."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    def _convert(obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (set, frozenset)):
            return list(obj)
        if isinstance(obj, tuple):
            return list(obj)
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    with open(filepath, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=_convert)
    logger.info("Saved JSON to %s", filepath)


def load_json(filepath: str | Path) -> Any:
    """Load a JSON file and return the parsed object."""
    with open(filepath, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Logging bootstrap
# ---------------------------------------------------------------------------

def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logger with a simple console handler."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
