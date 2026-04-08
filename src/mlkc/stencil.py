"""
Module 2 — Stencil Generator.

Generates random character matrices, partitions, stencil shapes, and handles
message embedding / extraction using the "camera zoom" stencil paradigm.

Reference:
    Anantharaman, G. & Ding, J. (2025). "A Camera Zoom-based Paper-Pencil Cipher
    Encryption Scheme atop Merkle-Hellman Knapsack Cryptosystem (Preliminary)."
    SIGMAA BIG MathFest 2025.
"""

from __future__ import annotations

import logging
import string
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Characters used to fill "noise" positions in the matrix
_FILL_ALPHABET = string.ascii_uppercase + string.digits


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class StencilKey:
    """Secret key that accompanies a stencil matrix.

    Attributes
    ----------
    stencil_sets : list[list[tuple[int, int]]]
        k groups of (row, col) coordinates — one group per partition chunk.
    permutation : list[int]
        The permutation sigma applied to the message before embedding.
    matrix_shape : tuple[int, int]
        (rows, cols) of the carrier matrix.
    partition : list[int]
        The partition used (lengths of each chunk).
    g_mapping : list[int]
        Mapping from partition index to stencil-set index (usually identity).
    """
    stencil_sets: list[list[tuple[int, int]]]
    permutation: list[int]
    matrix_shape: tuple[int, int]
    partition: list[int]
    g_mapping: list[int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "stencil_sets": [
                [[int(r), int(c)] for r, c in s] for s in self.stencil_sets
            ],
            "permutation": [int(x) for x in self.permutation],
            "matrix_shape": list(self.matrix_shape),
            "partition": [int(x) for x in self.partition],
            "g_mapping": [int(x) for x in self.g_mapping],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StencilKey":
        return cls(
            stencil_sets=[
                [(r, c) for r, c in s] for s in d["stencil_sets"]
            ],
            permutation=d["permutation"],
            matrix_shape=tuple(d["matrix_shape"]),
            partition=d["partition"],
            g_mapping=d["g_mapping"],
        )


# ---------------------------------------------------------------------------
# Matrix generation
# ---------------------------------------------------------------------------

def generate_random_matrix(
    rows: int = 16,
    cols: int = 26,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Create an rows x cols matrix filled with random uppercase ASCII characters.

    Returns a 2-D numpy array of single-character strings.
    """
    if rng is None:
        rng = np.random.default_rng()

    alphabet = list(_FILL_ALPHABET)
    indices = rng.integers(0, len(alphabet), size=(rows, cols))
    matrix = np.array([[alphabet[i] for i in row] for row in indices])
    return matrix


# ---------------------------------------------------------------------------
# Partition generator  (Fristedt-inspired, O(n) random sampling)
# ---------------------------------------------------------------------------

def generate_partition(
    msg_len: int,
    k: int,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Generate a random partition of *lmax* (>= msg_len) into *k* parts.

    Each part x_i >= 1 and sum(x_i) >= msg_len.  We use a simple
    "stars and bars" random composition: place msg_len items into k bins
    by sampling k-1 cut points uniformly in [0, msg_len].

    Time complexity: O(k log k) for sorting the cut points.
    """
    if rng is None:
        rng = np.random.default_rng()

    if k <= 0:
        raise ValueError("k must be positive")
    if msg_len <= 0:
        raise ValueError("msg_len must be positive")
    if k > msg_len:
        raise ValueError(f"k ({k}) cannot exceed msg_len ({msg_len})")

    # Stars-and-bars: pick k-1 cut points in {1, ..., msg_len-1}
    # to produce a composition of msg_len into k positive parts.
    cuts = sorted(rng.choice(range(1, msg_len), size=k - 1, replace=False))
    cuts = [0] + list(cuts) + [msg_len]
    parts = [int(cuts[i + 1] - cuts[i]) for i in range(k)]
    return parts


# ---------------------------------------------------------------------------
# Stencil shape generator
# ---------------------------------------------------------------------------

_SHAPE_GENERATORS: dict[str, Any] = {}   # registered below


def _register_shape(name: str):
    """Decorator to register a shape-generation function."""
    def decorator(fn):
        _SHAPE_GENERATORS[name] = fn
        return fn
    return decorator


@_register_shape("rect")
def _shape_rect(
    size: int, rows: int, cols: int, rng: np.random.Generator,
) -> list[tuple[int, int]]:
    """Rectangular block of cells."""
    # pick width/height whose product >= size
    h = max(1, int(rng.integers(1, min(size, rows) + 1)))
    w = max(1, (size + h - 1) // h)
    w = min(w, cols)
    # ensure we have enough cells
    actual = h * w
    if actual < size:
        h = min((size + w - 1) // w, rows)
        actual = h * w
    r0 = int(rng.integers(0, max(1, rows - h + 1)))
    c0 = int(rng.integers(0, max(1, cols - w + 1)))
    coords = [(r0 + dr, c0 + dc) for dr in range(h) for dc in range(w)]
    return coords[:size]


@_register_shape("L")
def _shape_L(
    size: int, rows: int, cols: int, rng: np.random.Generator,
) -> list[tuple[int, int]]:
    """L-shaped stencil."""
    arm = max(2, (size + 1) // 2)
    r0 = int(rng.integers(0, max(1, rows - arm)))
    c0 = int(rng.integers(0, max(1, cols - arm)))
    coords: list[tuple[int, int]] = []
    # vertical arm
    for dr in range(arm):
        coords.append((r0 + dr, c0))
    # horizontal arm (from bottom-left)
    for dc in range(1, arm):
        coords.append((r0 + arm - 1, c0 + dc))
    return coords[:size]


@_register_shape("T")
def _shape_T(
    size: int, rows: int, cols: int, rng: np.random.Generator,
) -> list[tuple[int, int]]:
    """T-shaped stencil."""
    arm = max(2, (size + 1) // 2)
    r0 = int(rng.integers(0, max(1, rows - arm)))
    c0 = int(rng.integers(0, max(1, cols - arm)))
    coords: list[tuple[int, int]] = []
    # horizontal top bar
    for dc in range(arm):
        coords.append((r0, c0 + dc))
    # vertical stem from center
    mid = arm // 2
    for dr in range(1, arm):
        coords.append((r0 + dr, c0 + mid))
    return coords[:size]


@_register_shape("scatter")
def _shape_scatter(
    size: int, rows: int, cols: int, rng: np.random.Generator,
) -> list[tuple[int, int]]:
    """Disconnected (scattered) random positions — Vitter-style reservoir sampling."""
    total_cells = rows * cols
    if size > total_cells:
        raise ValueError("Stencil size exceeds matrix capacity")

    # Use Vitter's Algorithm D approximation: sample *size* indices from [0, total_cells)
    indices = rng.choice(total_cells, size=size, replace=False)
    coords = [(int(idx // cols), int(idx % cols)) for idx in indices]
    return coords


def generate_stencil_sets(
    partition: list[int],
    rows: int,
    cols: int,
    rng: np.random.Generator | None = None,
    allowed_shapes: list[str] | None = None,
) -> list[list[tuple[int, int]]]:
    """Generate *k* stencil shapes, one per partition chunk.

    Parameters
    ----------
    partition : list[int]
        Partition of message length into k parts.
    rows, cols : int
        Matrix dimensions.
    rng : numpy Generator
    allowed_shapes : list of shape names, optional
        Defaults to all registered shapes.

    Returns
    -------
    List of coordinate lists — one per partition element.
    """
    if rng is None:
        rng = np.random.default_rng()
    if allowed_shapes is None:
        allowed_shapes = list(_SHAPE_GENERATORS.keys())

    total_cells = rows * cols
    total_needed = sum(partition)
    if total_needed > total_cells:
        raise ValueError(
            f"Total stencil capacity {total_needed} exceeds matrix size {total_cells}"
        )

    # To avoid overlaps we'll generate ALL needed positions at once, then slice
    all_indices = rng.choice(total_cells, size=total_needed, replace=False)
    all_coords = [(int(idx // cols), int(idx % cols)) for idx in all_indices]

    stencil_sets: list[list[tuple[int, int]]] = []
    offset = 0
    for chunk_size in partition:
        stencil_sets.append(all_coords[offset : offset + chunk_size])
        offset += chunk_size

    return stencil_sets


# ---------------------------------------------------------------------------
# Random permutation helpers
# ---------------------------------------------------------------------------

def generate_permutation(n: int, rng: np.random.Generator | None = None) -> list[int]:
    """Generate a random permutation of [0, n)."""
    if rng is None:
        rng = np.random.default_rng()
    return list(rng.permutation(n))


def apply_permutation(data: list, perm: list[int]) -> list:
    """Apply permutation: output[i] = data[perm[i]]."""
    return [data[p] for p in perm]


def invert_permutation(perm: list[int]) -> list[int]:
    """Compute the inverse of a permutation."""
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return inv


def apply_inverse_permutation(data: list, perm: list[int]) -> list:
    """Apply the inverse of *perm* to *data*: recover original order."""
    inv = invert_permutation(perm)
    return apply_permutation(data, inv)


# ---------------------------------------------------------------------------
# Message embedding / extraction
# ---------------------------------------------------------------------------

def embed_message(
    message_chars: list[str],
    rows: int = 16,
    cols: int = 26,
    k: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, StencilKey]:
    """Embed *message_chars* into a random matrix using stencil positions.

    Steps:
        1. Generate random partition of len(message_chars) into k parts.
        2. Generate stencil coordinate sets (one per partition chunk).
        3. Apply a random permutation sigma to message_chars.
        4. Place permuted characters at stencil positions.
        5. Fill remaining positions with random characters.
        6. Return (matrix, StencilKey).
    """
    if rng is None:
        rng = np.random.default_rng()

    msg_len = len(message_chars)
    if msg_len == 0:
        raise ValueError("Message must not be empty")
    if msg_len > rows * cols:
        raise ValueError("Message too long for the matrix dimensions")

    # Default k — pick a reasonable number of chunks
    if k is None:
        k = max(1, min(msg_len, int(np.ceil(np.sqrt(msg_len)))))

    # Step 1 — partition
    partition = generate_partition(msg_len, k, rng)

    # Step 2 — stencil sets
    stencil_sets = generate_stencil_sets(partition, rows, cols, rng)

    # Step 3 — random permutation sigma
    sigma = generate_permutation(msg_len, rng)
    permuted = apply_permutation(message_chars, sigma)

    # Step 4 — create matrix and embed
    matrix = generate_random_matrix(rows, cols, rng)

    idx = 0
    for stencil_coords in stencil_sets:
        for r, c in stencil_coords:
            matrix[r, c] = permuted[idx]
            idx += 1

    # g_mapping: identity — partition chunk i maps to stencil set i
    g_mapping = list(range(k))

    key = StencilKey(
        stencil_sets=stencil_sets,
        permutation=sigma,
        matrix_shape=(rows, cols),
        partition=partition,
        g_mapping=g_mapping,
    )

    logger.info(
        "Embedded %d chars into %dx%d matrix  k=%d",
        msg_len, rows, cols, k,
    )
    return matrix, key


def extract_message(matrix: np.ndarray, key: StencilKey) -> list[str]:
    """Extract message characters from *matrix* using *key*.

    1. Read characters at stencil positions (in stencil-set order).
    2. Apply the inverse permutation to recover original message order.
    """
    permuted_chars: list[str] = []
    for si in key.g_mapping:
        for r, c in key.stencil_sets[si]:
            permuted_chars.append(str(matrix[r, c]))

    # Invert sigma
    original_chars = apply_inverse_permutation(permuted_chars, key.permutation)
    return original_chars


# ---------------------------------------------------------------------------
# Pretty-print
# ---------------------------------------------------------------------------

def matrix_to_str(matrix: np.ndarray) -> str:
    """Render the matrix as a printable grid with spacing."""
    lines: list[str] = []
    for row in matrix:
        lines.append("  ".join(row))
    return "\n".join(lines)
