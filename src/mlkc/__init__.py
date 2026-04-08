"""
Camera Zoom-based Stencil Cipher atop Merkle-Hellman Knapsack Cryptosystem.

A Python implementation of the encryption scheme described in:
    Anantharaman, G. & Ding, J. (2025). "A Camera Zoom-based Paper-Pencil Cipher
    Encryption Scheme atop Merkle-Hellman Knapsack Cryptosystem (Preliminary)."
    SIGMAA BIG MathFest 2025.

Basic usage::

    import mlkc

    # Generate keys
    kp = mlkc.generate_keypair()

    # Encrypt
    ciphertext = mlkc.encrypt("Hello World", kp.public_key)

    # Decrypt
    plaintext = mlkc.decrypt(ciphertext, kp.private_key)

    # Full pipeline (encrypt + stencil embed + render image)
    result = mlkc.encrypt_pipeline("Secret Message", seed=42)

    # Decrypt pipeline
    recovered = mlkc.decrypt_pipeline(
        matrix=result["matrix"],
        stencil_key=result["stencil_key"],
        private_key=result["keypair"].private_key,
    )
"""

__version__ = "0.1.0"

# Core MHKC cryptosystem
from .mhkc import (
    generate_keypair,
    encrypt,
    decrypt,
    encrypt_bits,
    decrypt_to_bits,
    ciphertext_to_string,
    string_to_ciphertext,
    MHKCKeyPair,
    PublicKey,
    PrivateKey,
)

# Stencil embedding
from .stencil import (
    embed_message,
    extract_message,
    generate_random_matrix,
    generate_partition,
    generate_stencil_sets,
    generate_permutation,
    apply_permutation,
    apply_inverse_permutation,
    invert_permutation,
    StencilKey,
)

# Image rendering & OCR
from .ocr_camera import (
    render_matrix_image,
    zoom_in,
    direct_read_stencils,
    ocr_read_region,
    ocr_read_all_stencils,
    character_error_rate,
    word_error_rate,
)

# High-level pipelines
from .cli import encrypt_pipeline, decrypt_pipeline

__all__ = [
    # MHKC
    "generate_keypair", "encrypt", "decrypt",
    "encrypt_bits", "decrypt_to_bits",
    "ciphertext_to_string", "string_to_ciphertext",
    "MHKCKeyPair", "PublicKey", "PrivateKey",
    # Stencil
    "embed_message", "extract_message",
    "generate_random_matrix", "generate_partition", "generate_stencil_sets",
    "generate_permutation", "apply_permutation",
    "apply_inverse_permutation", "invert_permutation",
    "StencilKey",
    # OCR / Camera
    "render_matrix_image", "zoom_in", "direct_read_stencils",
    "ocr_read_region", "ocr_read_all_stencils",
    "character_error_rate", "word_error_rate",
    # Pipelines
    "encrypt_pipeline", "decrypt_pipeline",
]
