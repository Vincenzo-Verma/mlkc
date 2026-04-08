"""Unit tests for the Merkle-Hellman Knapsack Cryptosystem (mhkc.py)."""

import pytest
import numpy as np

from mlkc.mhkc import (
    generate_superincreasing_sequence,
    generate_keypair,
    encrypt,
    decrypt,
    encrypt_bits,
    decrypt_to_bits,
    ciphertext_to_string,
    string_to_ciphertext,
    _solve_superincreasing,
)
from mlkc.utils import mod_inverse, is_coprime


class TestSuperincreasingSequence:
    def test_length(self):
        seq = generate_superincreasing_sequence(8)
        assert len(seq) == 8

    def test_superincreasing_property(self):
        rng = np.random.default_rng(123)
        seq = generate_superincreasing_sequence(16, rng)
        running_sum = 0
        for val in seq:
            assert val > running_sum, f"{val} is not > {running_sum}"
            running_sum += val

    def test_deterministic_with_seed(self):
        s1 = generate_superincreasing_sequence(8, np.random.default_rng(0))
        s2 = generate_superincreasing_sequence(8, np.random.default_rng(0))
        assert s1 == s2


class TestKeyGeneration:
    def test_keypair_structure(self):
        kp = generate_keypair(block_size=8, rng=np.random.default_rng(42))
        assert len(kp.public_key.sequence) == 8
        assert len(kp.private_key.superincreasing_seq) == 8
        assert kp.private_key.q > sum(kp.private_key.superincreasing_seq)
        assert is_coprime(kp.private_key.r, kp.private_key.q)

    def test_public_key_derivation(self):
        kp = generate_keypair(block_size=8, rng=np.random.default_rng(42))
        priv = kp.private_key
        for i, b in enumerate(kp.public_key.sequence):
            assert b == (priv.r * priv.superincreasing_seq[i]) % priv.q

    def test_serialization_roundtrip(self):
        kp = generate_keypair(block_size=8, rng=np.random.default_rng(42))
        pub_dict = kp.public_key.to_dict()
        priv_dict = kp.private_key.to_dict()
        from mlkc.mhkc import PublicKey, PrivateKey
        pub2 = PublicKey.from_dict(pub_dict)
        priv2 = PrivateKey.from_dict(priv_dict)
        assert pub2.sequence == kp.public_key.sequence
        assert priv2.superincreasing_seq == kp.private_key.superincreasing_seq
        assert priv2.q == kp.private_key.q
        assert priv2.r == kp.private_key.r


class TestEncryptDecrypt:
    @pytest.fixture
    def keypair(self):
        return generate_keypair(block_size=8, rng=np.random.default_rng(42))

    def test_hello_world(self, keypair):
        pt = "Hello World"
        ct = encrypt(pt, keypair.public_key)
        recovered = decrypt(ct, keypair.private_key)
        assert recovered == pt

    def test_single_char(self, keypair):
        pt = "A"
        ct = encrypt(pt, keypair.public_key)
        recovered = decrypt(ct, keypair.private_key)
        assert recovered == pt

    def test_all_ascii(self, keypair):
        """Round-trip printable ASCII characters."""
        pt = "".join(chr(i) for i in range(32, 127))
        ct = encrypt(pt, keypair.public_key)
        recovered = decrypt(ct, keypair.private_key)
        assert recovered == pt

    def test_ciphertext_values_differ(self, keypair):
        ct1 = encrypt("A", keypair.public_key)
        ct2 = encrypt("B", keypair.public_key)
        assert ct1 != ct2

    def test_empty_plaintext_raises(self, keypair):
        with pytest.raises(ValueError, match="empty"):
            encrypt("", keypair.public_key)

    def test_empty_ciphertext_raises(self, keypair):
        with pytest.raises(ValueError, match="empty"):
            decrypt([], keypair.private_key)


class TestBitLevelEncryptDecrypt:
    def test_bits_roundtrip(self):
        kp = generate_keypair(block_size=8, rng=np.random.default_rng(99))
        original_bits = [1, 0, 1, 0, 0, 0, 0, 1]  # 'A' + high bit
        ct = encrypt_bits(original_bits, kp.public_key)
        recovered = decrypt_to_bits(ct, kp.private_key)
        assert recovered == original_bits


class TestSolveSubsetSum:
    def test_known_solution(self):
        seq = [1, 3, 7, 15]
        # target = 1 + 7 = 8 → bits [1, 0, 1, 0]
        bits = _solve_superincreasing(8, seq)
        assert bits == [1, 0, 1, 0]

    def test_all_selected(self):
        seq = [1, 3, 7, 15]
        bits = _solve_superincreasing(26, seq)
        assert bits == [1, 1, 1, 1]

    def test_none_selected(self):
        seq = [1, 3, 7, 15]
        bits = _solve_superincreasing(0, seq)
        assert bits == [0, 0, 0, 0]

    def test_bad_target_raises(self):
        seq = [1, 3, 7, 15]
        with pytest.raises(ValueError, match="Subset-sum failed"):
            _solve_superincreasing(2, seq)  # 2 is not representable


class TestCiphertextStringSerialization:
    def test_roundtrip(self):
        ct = [123, 456, 789, 0, 1001]
        s = ciphertext_to_string(ct)
        assert string_to_ciphertext(s) == ct
