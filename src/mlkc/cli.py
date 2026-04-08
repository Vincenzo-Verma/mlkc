"""
Module 5 — Main Pipeline & CLI.

End-to-end encrypt / decrypt demo tying together MHKC, stencil embedding,
image rendering, and OCR extraction.

Reference:
    Anantharaman, G. & Ding, J. (2025). "A Camera Zoom-based Paper-Pencil Cipher
    Encryption Scheme atop Merkle-Hellman Knapsack Cryptosystem (Preliminary)."
    SIGMAA BIG MathFest 2025.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from . import mhkc, stencil, ocr_camera
from .utils import save_json, load_json, setup_logging

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path.cwd() / "results"


# ═══════════════════════════════════════════════════════════════════════════
# Encrypt pipeline
# ═══════════════════════════════════════════════════════════════════════════

def encrypt_pipeline(
    plaintext: str,
    rows: int = 16,
    cols: int = 26,
    block_size: int = 8,
    seed: int | None = None,
    output_dir: str | Path | None = None,
) -> dict:
    """Full encryption pipeline.

    Steps:
        1. Generate MHKC key pair.
        2. Encrypt plaintext -> ciphertext integers.
        3. Encode ciphertext as character string for matrix embedding.
        4. Generate partition & stencil sets.
        5. Embed ciphertext chars into a random matrix (with permutation).
        6. Render matrix as PNG image.
        7. Save secret key to JSON.

    Returns
    -------
    dict with keys: 'image_path', 'key_path', 'matrix', 'stencil_key',
                    'keypair', 'ciphertext', 'ciphertext_str'
    """
    if output_dir is None:
        output_dir = OUTPUT_DIR
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    # Step 1 — MHKC key generation
    logger.info("Step 1: Generating MHKC key pair (block_size=%d)", block_size)
    kp = mhkc.generate_keypair(block_size=block_size, rng=rng)

    # Step 2 — Encrypt
    logger.info("Step 2: Encrypting plaintext (%d chars)", len(plaintext))
    ct_values = mhkc.encrypt(plaintext, kp.public_key)

    # Step 3 — Encode ciphertext integers as a placeable string
    # We use comma-separated representation, then embed those characters
    ct_str = mhkc.ciphertext_to_string(ct_values)
    ct_chars = list(ct_str.upper())  # uppercase for matrix compatibility
    logger.info(
        "Step 3: Ciphertext string length = %d chars  (%d integers)",
        len(ct_chars), len(ct_values),
    )

    # Ensure the matrix can hold the ciphertext string
    needed = len(ct_chars)
    actual_rows = rows
    actual_cols = cols
    while actual_rows * actual_cols < needed:
        actual_rows += 4
        actual_cols += 4
        logger.warning(
            "Matrix too small — expanding to %dx%d", actual_rows, actual_cols,
        )

    # Step 4 + 5 — Partition, stencil, embed
    logger.info("Step 4-5: Embedding into %dx%d matrix", actual_rows, actual_cols)
    matrix, skey = stencil.embed_message(
        ct_chars, rows=actual_rows, cols=actual_cols, rng=rng,
    )

    # Step 6 — Render image
    # Gather all stencil coords for optional highlighting
    all_coords: list[tuple[int, int]] = []
    for si in skey.g_mapping:
        all_coords.extend(skey.stencil_sets[si])

    image_path = output_dir / "encrypted_matrix.png"
    logger.info("Step 6: Rendering matrix image → %s", image_path)
    ocr_camera.render_matrix_image(
        matrix, font_size=20, highlight_coords=all_coords, filepath=image_path,
    )

    # Also save a "clean" version (no highlights) for OCR
    clean_path = output_dir / "encrypted_matrix_clean.png"
    img = ocr_camera.render_matrix_image(matrix, font_size=20, filepath=clean_path)

    # Step 7 — Save secret key JSON
    key_path = output_dir / "secret_key.json"
    secret = {
        "mhkc_private_key": kp.private_key.to_dict(),
        "mhkc_public_key": kp.public_key.to_dict(),
        "stencil_key": skey.to_dict(),
        "ciphertext_length": len(ct_chars),
        "plaintext_length": len(plaintext),
    }
    save_json(secret, key_path)
    logger.info("Step 7: Secret key saved → %s", key_path)

    print(f"\n{'='*60}")
    print("ENCRYPTION COMPLETE")
    print(f"{'='*60}")
    print(f"  Plaintext       : {plaintext!r}")
    print(f"  Ciphertext ints : {ct_values}")
    print(f"  Matrix size     : {actual_rows} x {actual_cols}")
    print(f"  Stencil chunks  : {len(skey.partition)}")
    print(f"  Image           : {image_path}")
    print(f"  Secret key      : {key_path}")
    print(f"{'='*60}\n")

    return {
        "image_path": str(image_path),
        "clean_image_path": str(clean_path),
        "key_path": str(key_path),
        "matrix": matrix,
        "stencil_key": skey,
        "keypair": kp,
        "ciphertext": ct_values,
        "ciphertext_str": ct_str,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Decrypt pipeline
# ═══════════════════════════════════════════════════════════════════════════

def decrypt_pipeline(
    image_path: str | Path | None = None,
    key_path: str | Path | None = None,
    matrix: np.ndarray | None = None,
    stencil_key: stencil.StencilKey | None = None,
    private_key: mhkc.PrivateKey | None = None,
    use_ocr: bool = False,
    zoom_factor: float = 4.0,
) -> str:
    """Full decryption pipeline.

    Can operate in two modes:
    - **File mode**: provide image_path + key_path (loads from disk).
    - **Object mode**: provide matrix + stencil_key + private_key directly.

    Steps:
        1. Load secret key.
        2. Extract ciphertext chars from matrix (OCR or direct read).
        3. Apply inverse permutation.
        4. Parse ciphertext string -> integer list.
        5. Decrypt via MHKC trapdoor.

    Returns the recovered plaintext string.
    """
    # --- resolve inputs ---
    if matrix is None or stencil_key is None or private_key is None:
        if key_path is None:
            raise ValueError("Must provide key_path or (matrix + stencil_key + private_key)")
        secret = load_json(key_path)
        private_key = mhkc.PrivateKey.from_dict(secret["mhkc_private_key"])
        stencil_key = stencil.StencilKey.from_dict(secret["stencil_key"])

    # Step 2 — Extract characters from matrix
    if use_ocr and image_path is not None:
        logger.info("Step 2: OCR extraction (zoom=%.1f)", zoom_factor)
        from PIL import Image
        img = Image.open(image_path)
        ocr_strings = ocr_camera.ocr_read_all_stencils(
            img,
            stencil_key.stencil_sets,
            stencil_key.g_mapping,
            zoom_factor=zoom_factor,
        )
        permuted_chars = list("".join(ocr_strings))
    else:
        if matrix is None:
            raise ValueError("Matrix is required for direct (non-OCR) extraction")
        logger.info("Step 2: Direct matrix extraction")
        permuted_chars = ocr_camera.direct_read_stencils(
            matrix, stencil_key.stencil_sets, stencil_key.g_mapping,
        )

    # Step 3 — Inverse permutation → recover ciphertext order
    logger.info("Step 3: Applying inverse permutation")
    original_chars = stencil.apply_inverse_permutation(
        permuted_chars, stencil_key.permutation,
    )

    # Step 4 — Parse ciphertext string
    ct_str = "".join(original_chars)
    logger.info("Step 4: Parsing ciphertext string (%d chars)", len(ct_str))
    ct_values = mhkc.string_to_ciphertext(ct_str)

    # Step 5 — MHKC decrypt
    logger.info("Step 5: MHKC decryption (%d blocks)", len(ct_values))
    recovered = mhkc.decrypt(ct_values, private_key)

    # Strip trailing null bytes (from block padding)
    recovered = recovered.rstrip("\x00")

    print(f"\n{'='*60}")
    print("DECRYPTION COMPLETE")
    print(f"{'='*60}")
    print(f"  Recovered text  : {recovered!r}")
    print(f"{'='*60}\n")

    return recovered


# ═══════════════════════════════════════════════════════════════════════════
# End-to-end demo
# ═══════════════════════════════════════════════════════════════════════════

def demo(
    plaintext: str = "Hello World",
    seed: int = 42,
    rows: int = 16,
    cols: int = 26,
) -> None:
    """Run the full encrypt -> decrypt round-trip and verify correctness."""
    print("\n" + "=" * 60)
    print("CAMERA ZOOM STENCIL CIPHER — END-TO-END DEMO")
    print("=" * 60)
    print(f"Original plaintext: {plaintext!r}\n")

    # Encrypt
    enc = encrypt_pipeline(
        plaintext, rows=rows, cols=cols, seed=seed,
    )

    # Decrypt (direct matrix read — no OCR dependency)
    recovered = decrypt_pipeline(
        matrix=enc["matrix"],
        stencil_key=enc["stencil_key"],
        private_key=enc["keypair"].private_key,
        use_ocr=False,
    )

    # Verify
    print("=" * 60)
    print("VERIFICATION")
    print("=" * 60)
    print(f"  Original  : {plaintext!r}")
    print(f"  Recovered : {recovered!r}")

    if recovered == plaintext:
        print("  Result    : SUCCESS — perfect round-trip")
    else:
        # Character-level comparison
        matches = sum(1 for a, b in zip(plaintext, recovered) if a == b)
        total = max(len(plaintext), len(recovered))
        accuracy = matches / total * 100
        print(f"  Result    : MISMATCH — {accuracy:.1f}% character accuracy")
    print("=" * 60 + "\n")


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Camera Zoom Stencil Cipher — MHKC Pipeline",
    )
    sub = parser.add_subparsers(dest="command")

    # demo
    p_demo = sub.add_parser("demo", help="Run end-to-end demo")
    p_demo.add_argument("-m", "--message", default="Hello World")
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--rows", type=int, default=16)
    p_demo.add_argument("--cols", type=int, default=26)

    # encrypt
    p_enc = sub.add_parser("encrypt", help="Encrypt a message")
    p_enc.add_argument("message")
    p_enc.add_argument("--seed", type=int, default=None)
    p_enc.add_argument("--rows", type=int, default=16)
    p_enc.add_argument("--cols", type=int, default=26)
    p_enc.add_argument("-o", "--output", default=None)

    # decrypt
    p_dec = sub.add_parser("decrypt", help="Decrypt from key file")
    p_dec.add_argument("key_file", help="Path to secret_key.json")
    p_dec.add_argument("--image", default=None, help="Path to matrix image for OCR")
    p_dec.add_argument("--ocr", action="store_true", help="Use OCR instead of direct read")

    # benchmark
    p_bench = sub.add_parser("benchmark", help="Run all benchmarks")
    p_bench.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    setup_logging()

    if args.command == "demo":
        demo(plaintext=args.message, seed=args.seed, rows=args.rows, cols=args.cols)

    elif args.command == "encrypt":
        encrypt_pipeline(
            args.message,
            rows=args.rows,
            cols=args.cols,
            seed=args.seed,
            output_dir=args.output,
        )

    elif args.command == "decrypt":
        decrypt_pipeline(
            key_path=args.key_file,
            image_path=args.image,
            use_ocr=args.ocr,
        )

    elif args.command == "benchmark":
        from . import benchmark
        benchmark.run_all(seed=args.seed)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
