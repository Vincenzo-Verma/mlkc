"""Unit tests for the stencil generator (stencil.py)."""

import pytest
import numpy as np

from mlkc.stencil import (
    generate_random_matrix,
    generate_partition,
    generate_stencil_sets,
    generate_permutation,
    apply_permutation,
    apply_inverse_permutation,
    invert_permutation,
    embed_message,
    extract_message,
    matrix_to_str,
    StencilKey,
)


class TestMatrixGeneration:
    def test_shape(self):
        mat = generate_random_matrix(16, 26)
        assert mat.shape == (16, 26)

    def test_all_uppercase_or_digit(self):
        mat = generate_random_matrix(8, 8, rng=np.random.default_rng(0))
        for row in mat:
            for ch in row:
                assert ch.isalpha() or ch.isdigit()

    def test_deterministic(self):
        m1 = generate_random_matrix(4, 4, rng=np.random.default_rng(7))
        m2 = generate_random_matrix(4, 4, rng=np.random.default_rng(7))
        assert np.array_equal(m1, m2)


class TestPartition:
    def test_sum_equals_msg_len(self):
        parts = generate_partition(20, 5, rng=np.random.default_rng(0))
        assert sum(parts) == 20
        assert len(parts) == 5

    def test_all_positive(self):
        for seed in range(50):
            parts = generate_partition(30, 6, rng=np.random.default_rng(seed))
            assert all(p > 0 for p in parts)

    def test_k_equals_one(self):
        parts = generate_partition(15, 1)
        assert parts == [15]

    def test_k_exceeds_msg_len_raises(self):
        with pytest.raises(ValueError):
            generate_partition(3, 5)


class TestStencilSets:
    def test_total_positions(self):
        partition = [5, 3, 7]
        sets = generate_stencil_sets(partition, 10, 10, rng=np.random.default_rng(0))
        assert len(sets) == 3
        assert len(sets[0]) == 5
        assert len(sets[1]) == 3
        assert len(sets[2]) == 7

    def test_no_overlap(self):
        partition = [10, 10, 10]
        sets = generate_stencil_sets(partition, 10, 10, rng=np.random.default_rng(0))
        all_coords = [coord for s in sets for coord in s]
        assert len(all_coords) == len(set(all_coords))

    def test_within_bounds(self):
        partition = [5, 5]
        sets = generate_stencil_sets(partition, 8, 8, rng=np.random.default_rng(0))
        for s in sets:
            for r, c in s:
                assert 0 <= r < 8
                assert 0 <= c < 8


class TestPermutation:
    def test_permutation_is_valid(self):
        perm = generate_permutation(10, rng=np.random.default_rng(0))
        assert sorted(perm) == list(range(10))

    def test_apply_and_invert(self):
        data = list("ABCDEFGH")
        perm = generate_permutation(8, rng=np.random.default_rng(42))
        permuted = apply_permutation(data, perm)
        recovered = apply_inverse_permutation(permuted, perm)
        assert recovered == data

    def test_identity_permutation(self):
        perm = list(range(5))
        data = [10, 20, 30, 40, 50]
        assert apply_permutation(data, perm) == data

    def test_inverse_of_inverse(self):
        perm = generate_permutation(6, rng=np.random.default_rng(7))
        inv = invert_permutation(perm)
        inv_inv = invert_permutation(inv)
        assert inv_inv == perm


class TestEmbedExtract:
    def test_roundtrip(self):
        rng = np.random.default_rng(42)
        msg = list("HELLOWORLD")
        mat, key = embed_message(msg, rows=8, cols=8, rng=rng)
        recovered = extract_message(mat, key)
        assert recovered == msg

    def test_various_lengths(self):
        for length in [1, 5, 10, 20]:
            rng = np.random.default_rng(length)
            msg = [chr(65 + i % 26) for i in range(length)]
            mat, key = embed_message(msg, rows=8, cols=8, rng=rng)
            assert extract_message(mat, key) == msg

    def test_message_too_long_raises(self):
        msg = list("A" * 100)
        with pytest.raises(ValueError, match="too long"):
            embed_message(msg, rows=4, cols=4)


class TestStencilKeySerialization:
    def test_roundtrip(self):
        rng = np.random.default_rng(42)
        msg = list("TEST")
        _, key = embed_message(msg, rows=8, cols=8, rng=rng)
        d = key.to_dict()
        key2 = StencilKey.from_dict(d)
        assert key2.permutation == key.permutation
        assert key2.matrix_shape == key.matrix_shape
        assert key2.partition == key.partition
        assert key2.g_mapping == key.g_mapping
        for s1, s2 in zip(key.stencil_sets, key2.stencil_sets):
            assert s1 == s2


class TestMatrixToStr:
    def test_output_format(self):
        mat = np.array([["A", "B"], ["C", "D"]])
        s = matrix_to_str(mat)
        lines = s.strip().split("\n")
        assert len(lines) == 2
        assert "A" in lines[0] and "B" in lines[0]
