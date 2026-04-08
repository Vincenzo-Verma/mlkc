"""
Module 1 — Merkle-Hellman Knapsack Cryptosystem (MHKC).

Implements key generation, encryption, and decryption using the classic
Merkle-Hellman trapdoor knapsack scheme.

Reference:
    Anantharaman, G. & Ding, J. (2025). "A Camera Zoom-based Paper-Pencil Cipher
    Encryption Scheme atop Merkle-Hellman Knapsack Cryptosystem (Preliminary)."
    SIGMAA BIG MathFest 2025.

    Original scheme: Merkle, R. & Hellman, M. (1978).
    "Hiding information and signatures in trapdoor knapsacks."
    IEEE Transactions on Information Theory.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .utils import (
    extended_gcd,
    is_coprime,
    mod_inverse,
    next_prime_above,
    text_to_bits,
    bits_to_text,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class PrivateKey:
    """MHKC private (trapdoor) key."""
    superincreasing_seq: list[int]   # a_1 … a_n  (superincreasing)
    q: int                            # modulus, q > sum(a_i)
    r: int                            # multiplier, gcd(r, q) == 1
    block_size: int = 8

    def to_dict(self) -> dict[str, Any]:
        return {
            "superincreasing_seq": self.superincreasing_seq,
            "q": self.q,
            "r": self.r,
            "block_size": self.block_size,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PrivateKey":
        return cls(
            superincreasing_seq=d["superincreasing_seq"],
            q=d["q"],
            r=d["r"],
            block_size=d.get("block_size", 8),
        )


@dataclass
class PublicKey:
    """MHKC public key — the transformed knapsack sequence."""
    sequence: list[int]              # b_i = (r * a_i) mod q
    block_size: int = 8

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "block_size": self.block_size,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PublicKey":
        return cls(
            sequence=d["sequence"],
            block_size=d.get("block_size", 8),
        )


@dataclass
class MHKCKeyPair:
    """A complete MHKC key pair."""
    public_key: PublicKey
    private_key: PrivateKey


# ---------------------------------------------------------------------------
# Key generation
# ---------------------------------------------------------------------------

def generate_superincreasing_sequence(
    n: int,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Generate a superincreasing sequence of *n* positive integers.

    A sequence {a_1, ..., a_n} is superincreasing when every element is
    strictly greater than the sum of all preceding elements:
        a_i > sum(a_1 .. a_{i-1})   for all i >= 2

    We pick a_1 in [1, 10] and each subsequent element in
    (sum_so_far, 2*sum_so_far].
    """
    if rng is None:
        rng = np.random.default_rng()

    seq: list[int] = [int(rng.integers(1, 11))]
    running_sum = seq[0]

    for _ in range(1, n):
        # a_i must be > running_sum; we pick from (running_sum, 2*running_sum]
        a_i = int(rng.integers(running_sum + 1, 2 * running_sum + 2))
        seq.append(a_i)
        running_sum += a_i

    return seq


def generate_keypair(
    block_size: int = 8,
    rng: np.random.Generator | None = None,
) -> MHKCKeyPair:
    """Generate a full MHKC key pair.

    Parameters
    ----------
    block_size : int
        Number of bits per encryption block (default 8 for ASCII).
    rng : numpy Generator, optional
        Seedable RNG for reproducibility.

    Returns
    -------
    MHKCKeyPair
        Contains public and private keys.
    """
    if rng is None:
        rng = np.random.default_rng()

    # Step 1 — superincreasing sequence
    a = generate_superincreasing_sequence(block_size, rng)
    total = sum(a)

    # Step 2 — modulus q > total
    q = next_prime_above(int(rng.integers(total + 1, 2 * total + 2)))

    # Step 3 — random r coprime to q, 2 <= r < q
    r = int(rng.integers(2, q))
    while not is_coprime(r, q):
        r = int(rng.integers(2, q))

    # Step 4 — public key: b_i = (r * a_i) mod q
    b = [(r * ai) % q for ai in a]

    logger.info(
        "MHKC key generated  block_size=%d  q=%d  r=%d  sum(a)=%d",
        block_size, q, r, total,
    )

    priv = PrivateKey(superincreasing_seq=a, q=q, r=r, block_size=block_size)
    pub = PublicKey(sequence=b, block_size=block_size)
    return MHKCKeyPair(public_key=pub, private_key=priv)


# ---------------------------------------------------------------------------
# Encryption
# ---------------------------------------------------------------------------

def encrypt(plaintext: str, public_key: PublicKey) -> list[int]:
    """Encrypt a plaintext string using the MHKC public key.

    1. Convert plaintext → bit string.
    2. Split into *block_size*-bit blocks.
    3. For each block, ciphertext_j = sum(b_i * bit_i).

    Returns a list of integer ciphertext values (one per block).
    """
    if not plaintext:
        raise ValueError("Plaintext must not be empty")

    bs = public_key.block_size
    bits = text_to_bits(plaintext, bs)

    # Pad last block with zeros if necessary
    remainder = len(bits) % bs
    if remainder != 0:
        bits.extend([0] * (bs - remainder))

    ciphertext: list[int] = []
    for i in range(0, len(bits), bs):
        block = bits[i : i + bs]
        c = sum(b * bit for b, bit in zip(public_key.sequence, block))
        ciphertext.append(c)

    logger.info("Encrypted %d chars → %d cipher values", len(plaintext), len(ciphertext))
    return ciphertext


def encrypt_bits(bits: list[int], public_key: PublicKey) -> list[int]:
    """Encrypt a raw bit list (must be a multiple of block_size)."""
    bs = public_key.block_size
    if len(bits) % bs != 0:
        raise ValueError(f"Bit list length {len(bits)} is not a multiple of block_size {bs}")
    ciphertext: list[int] = []
    for i in range(0, len(bits), bs):
        block = bits[i : i + bs]
        c = sum(b * bit for b, bit in zip(public_key.sequence, block))
        ciphertext.append(c)
    return ciphertext


# ---------------------------------------------------------------------------
# Decryption (trapdoor)
# ---------------------------------------------------------------------------

def decrypt(ciphertext: list[int], private_key: PrivateKey) -> str:
    """Decrypt a list of ciphertext integers using the MHKC private key.

    1. Compute r_inv = r^{-1} mod q.
    2. For each cipher value c, compute c' = (r_inv * c) mod q.
    3. Solve the subset sum on the superincreasing sequence → bit block.
    4. Concatenate blocks → plaintext string.
    """
    if not ciphertext:
        raise ValueError("Ciphertext list must not be empty")

    r_inv = mod_inverse(private_key.r, private_key.q)
    a = private_key.superincreasing_seq
    bs = private_key.block_size
    all_bits: list[int] = []

    for c in ciphertext:
        # Step 2 — transform back
        c_prime = (r_inv * c) % private_key.q

        # Step 3 — greedy subset-sum on superincreasing sequence
        block = _solve_superincreasing(c_prime, a)
        all_bits.extend(block)

    return bits_to_text(all_bits, bs)


def decrypt_to_bits(ciphertext: list[int], private_key: PrivateKey) -> list[int]:
    """Decrypt to a raw bit list (without text conversion)."""
    r_inv = mod_inverse(private_key.r, private_key.q)
    a = private_key.superincreasing_seq
    all_bits: list[int] = []
    for c in ciphertext:
        c_prime = (r_inv * c) % private_key.q
        block = _solve_superincreasing(c_prime, a)
        all_bits.extend(block)
    return all_bits


def _solve_superincreasing(target: int, seq: list[int]) -> list[int]:
    """Solve subset-sum on a superincreasing sequence via greedy (largest-first).

    Returns a bit vector of length len(seq).
    """
    n = len(seq)
    bits = [0] * n
    remainder = target

    # Greedy from largest to smallest
    for i in range(n - 1, -1, -1):
        if seq[i] <= remainder:
            bits[i] = 1
            remainder -= seq[i]

    if remainder != 0:
        raise ValueError(
            f"Subset-sum failed: residual {remainder} after greedy solve "
            f"(target={target})"
        )
    return bits


# ---------------------------------------------------------------------------
# Convenience: encrypt/decrypt with string representation of ciphertext
# ---------------------------------------------------------------------------

def ciphertext_to_string(ciphertext: list[int]) -> str:
    """Encode ciphertext integers as a comma-separated string."""
    return ",".join(str(c) for c in ciphertext)


def string_to_ciphertext(s: str) -> list[int]:
    """Decode a comma-separated ciphertext string back to integers."""
    return [int(x.strip()) for x in s.split(",") if x.strip()]
