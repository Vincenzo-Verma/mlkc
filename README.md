# Camera Zoom-based Stencil Cipher atop Merkle-Hellman Knapsack Cryptosystem

A Python implementation of the encryption scheme described in:

> Anantharaman, G. & Ding, J. (2025). "A Camera Zoom-based Paper-Pencil Cipher
> Encryption Scheme atop Merkle-Hellman Knapsack Cryptosystem (Preliminary)."
> SIGMAA BIG MathFest 2025.

## Overview

This system hides encrypted text inside a matrix of random characters using
**stencils** (coordinate patterns) to locate the real ciphertext. The
**Merkle-Hellman Knapsack Cryptosystem (MHKC)** provides the underlying
encryption, and a simulated **Camera/OCR** pipeline reads and decrypts
the matrix.

## Installation

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.
All dependencies are declared in `pyproject.toml` and locked in `uv.lock`.

```bash
# Install uv (if not already installed)
# Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Sync the project (installs all dependencies automatically)
uv sync --extra dev
```

uv will automatically create a virtual environment in `.venv/` and install
all required packages. No manual `pip install` needed.

For OCR support, install [Tesseract OCR](https://github.com/tesseract-ocr/tesseract)
separately and ensure `tesseract` is on your PATH. Then add the Python binding:

```bash
uv sync --extra ocr
```

### Install as a library

Since `mlkc` is a proper Python package, you can install it into any project:

```bash
uv add mlkc --path /path/to/mlkc
# or with pip
pip install /path/to/mlkc
```

## Usage as a Library

```python
import mlkc

# Generate MHKC key pair
kp = mlkc.generate_keypair(block_size=8)

# Encrypt a message
ciphertext = mlkc.encrypt("Hello World", kp.public_key)

# Decrypt the message
plaintext = mlkc.decrypt(ciphertext, kp.private_key)
print(plaintext)  # "Hello World"
```

### Full pipeline (encrypt + stencil embed + image render)

```python
import mlkc

# Encrypt and embed into a matrix image
result = mlkc.encrypt_pipeline("Secret Message", seed=42)
# result["image_path"]   -> path to rendered matrix PNG
# result["key_path"]     -> path to secret_key.json
# result["matrix"]       -> numpy array of the matrix
# result["stencil_key"]  -> StencilKey for extraction
# result["keypair"]      -> MHKCKeyPair

# Decrypt from the pipeline result
recovered = mlkc.decrypt_pipeline(
    matrix=result["matrix"],
    stencil_key=result["stencil_key"],
    private_key=result["keypair"].private_key,
)
print(recovered)  # "Secret Message"
```

### Using individual modules

```python
from mlkc.mhkc import generate_keypair, encrypt, decrypt
from mlkc.stencil import embed_message, extract_message
from mlkc.ocr_camera import render_matrix_image, zoom_in

# Low-level MHKC operations
kp = generate_keypair(block_size=8)
ct = encrypt("test", kp.public_key)
pt = decrypt(ct, kp.private_key)

# Stencil operations
import numpy as np
msg_chars = list("HELLO")
matrix, key = embed_message(msg_chars, rows=8, cols=8, rng=np.random.default_rng(42))
recovered = extract_message(matrix, key)

# Render matrix as image
img = render_matrix_image(matrix, font_size=20, filepath="matrix.png")
```

## CLI Quick Start

```bash
# End-to-end demo
uv run mlkc demo -m "Hello World"

# Or via python -m
uv run python -m mlkc demo -m "Hello World"

# Encrypt a message
uv run mlkc encrypt "Secret Message" --seed 42

# Decrypt from key file
uv run mlkc decrypt results/secret_key.json

# Run benchmarks (generates CSV + PNG in results/)
uv run mlkc benchmark
```

## Running Tests

```bash
uv run pytest tests/ -v
```

## CLI Reference

```
mlkc <command> [options]

Commands:
  demo       Run full encrypt -> decrypt round-trip with verification
  encrypt    Encrypt a message and save image + key
  decrypt    Decrypt from a secret key file
  benchmark  Run speed, OCR accuracy, and security benchmarks

Options (demo / encrypt):
  -m, --message    Plaintext message (default: "Hello World")
  --seed           RNG seed for reproducibility
  --rows           Matrix row count (default: 16)
  --cols           Matrix column count (default: 26)
  -o, --output     Output directory (default: results/)

Options (decrypt):
  key_file         Path to secret_key.json
  --image          Path to matrix image (for OCR mode)
  --ocr            Use OCR extraction instead of direct read
```

## Architecture

### System Overview

```mermaid
graph TB
    subgraph "Encryption Pipeline"
        A[Plaintext] --> B[MHKC Encrypt]
        B --> C[Ciphertext Integers]
        C --> D[String Encoding]
        D --> E[Partition into k Chunks]
        E --> F[Generate Stencil Coordinates]
        F --> G[Embed into N x M Matrix]
        G --> H["Apply Permutation &sigma;"]
        H --> I[Render as PNG Image]
    end

    subgraph "Key Material"
        K1[MHKC Public Key] -.-> B
        K2[MHKC Private Key] -.-> P
        K3[Stencil Key + Permutation] -.-> L
    end

    subgraph "Decryption Pipeline"
        I --> J[Camera Zoom into Stencil Regions]
        J --> K[OCR Character Extraction]
        K --> L["Inverse Permutation &sigma;&sup1;"]
        L --> M[Parse Ciphertext String]
        M --> N[Ciphertext Integers]
        N --> P[MHKC Decrypt via Trapdoor]
        P --> Q[Recovered Plaintext]
    end

    style A fill:#4CAF50,color:#fff
    style Q fill:#4CAF50,color:#fff
    style I fill:#2196F3,color:#fff
```

### MHKC Cryptosystem Flow

```mermaid
graph LR
    subgraph "Key Generation"
        A1["Super&shy;increasing Sequence<br/>a = {a1, a2, ..., an}"] --> A2["Choose q > &sum;a_i<br/>(prime modulus)"]
        A2 --> A3["Choose r coprime to q"]
        A3 --> A4["Public Key<br/>b_i = (r &middot; a_i) mod q"]
    end

    subgraph "Encrypt (Public Key)"
        B1[Plaintext char] --> B2[8-bit binary block]
        B2 --> B3["c = &sum; b_i &middot; bit_i"]
        B3 --> B4[Ciphertext integer]
    end

    subgraph "Decrypt (Trapdoor)"
        C1[Ciphertext c] --> C2["c' = (r&sup1; &middot; c) mod q"]
        C2 --> C3["Greedy subset-sum<br/>on superincreasing seq"]
        C3 --> C4[Recovered bits]
        C4 --> C5[Plaintext char]
    end

    style A4 fill:#FF9800,color:#fff
    style B4 fill:#F44336,color:#fff
    style C5 fill:#4CAF50,color:#fff
```

### Stencil Embedding Process

```mermaid
graph TD
    M1["Ciphertext String<br/>'698,2171,2173,...'"] --> M2["Partition into k chunks<br/>[8, 12, 7, ...]"]
    M2 --> M3["Generate k Stencil Sets<br/>(non-overlapping coordinates)"]
    M3 --> M4["Apply random permutation &sigma;"]
    M4 --> M5["Place chars at stencil<br/>positions in matrix"]
    M5 --> M6["Fill remaining cells<br/>with random chars"]
    M6 --> M7["Final N x M Matrix"]

    subgraph "16 x 26 Matrix Example"
        M7 --> M8["Q W <b>6</b> R T <b>9</b> Y ...<br/>A <b>8</b> D F G H <b>,</b> ...<br/>... (stencil cells bold)"]
    end

    style M1 fill:#9C27B0,color:#fff
    style M7 fill:#2196F3,color:#fff
```

### Module Dependency Graph

```mermaid
graph BT
    utils["utils.py<br/><i>Math, I/O, Logging</i>"]
    mhkc["mhkc.py<br/><i>Knapsack Cryptosystem</i>"]
    stencil["stencil.py<br/><i>Matrix & Stencils</i>"]
    ocr["ocr_camera.py<br/><i>Rendering & OCR</i>"]
    bench["benchmark.py<br/><i>Speed, Accuracy, Security</i>"]
    cli["cli.py<br/><i>Pipeline & CLI</i>"]
    init["__init__.py<br/><i>Public API</i>"]

    mhkc --> utils
    stencil -.-> |"no dependency"| utils
    ocr -.-> |"no dependency"| utils
    bench --> mhkc
    bench --> stencil
    bench --> ocr
    cli --> mhkc
    cli --> stencil
    cli --> ocr
    cli --> utils
    init --> mhkc
    init --> stencil
    init --> ocr
    init --> cli

    style init fill:#1565C0,color:#fff
    style cli fill:#0D47A1,color:#fff
    style bench fill:#6A1B9A,color:#fff
    style mhkc fill:#E65100,color:#fff
    style stencil fill:#2E7D32,color:#fff
    style ocr fill:#00838F,color:#fff
    style utils fill:#616161,color:#fff
```

### Security Model

```mermaid
graph LR
    subgraph "Attacker must break ALL layers"
        L1["Layer 1: MHKC<br/>Subset-sum problem<br/>(NP-hard)"]
        L2["Layer 2: Stencil<br/>Guess k positions<br/>from |S| candidates<br/>P1 = 1/C(|S|,k)"]
        L3["Layer 3: Permutation<br/>Guess ordering<br/>P2 = 1/l!"]
    end

    L1 --- L2 --- L3 --> P["Combined P = P1 &middot; P2"]
    P --> EX["Example:<br/>l=100, |S|=40000, k=20<br/>P &asymp; 10^(-232)"]

    style EX fill:#D32F2F,color:#fff
    style P fill:#F44336,color:#fff
```

## Project Structure

```
mlkc/
  src/mlkc/              Python package
    __init__.py           Public API — import mlkc
    __main__.py           python -m mlkc entry point
    mhkc.py               Merkle-Hellman Knapsack Cryptosystem
    stencil.py             Stencil/matrix generation and embedding
    ocr_camera.py          Image rendering, zoom simulation, OCR
    benchmark.py           Speed, accuracy, and security benchmarks
    cli.py                 End-to-end pipeline and CLI
    utils.py               Shared math and I/O helpers
  tests/
    test_mhkc.py           18 tests  MHKC encrypt/decrypt/keys
    test_stencil.py        17 tests  Matrix, partition, permutation, embed/extract
    test_ocr.py            16 tests  Rendering, zoom, direct read, error rates
  results/                 Benchmark outputs (CSV, PNG)
  pyproject.toml           Project config, dependencies, and build system
  uv.lock                  Locked dependency versions
```

## Modules

| Module | Description |
|--------|-------------|
| `mlkc.mhkc` | Key generation (superincreasing sequence, modular arithmetic), encryption (subset-sum), decryption (trapdoor via modular inverse) |
| `mlkc.stencil` | Random matrix generation, Fristedt-inspired partitioning, stencil shape generation (rect, L, T, scatter), message embedding with permutation |
| `mlkc.ocr_camera` | PIL-based matrix rendering, zoom-in cropping, pytesseract OCR, CER/WER metrics |
| `mlkc.benchmark` | MHKC vs AES-128 speed comparison, OCR accuracy heatmap, security parameter surface plot |
| `mlkc.cli` | Full encrypt/decrypt pipeline, CLI interface, verification |
| `mlkc.utils` | Extended GCD, modular inverse, primality testing, text-to-bits conversion, JSON I/O |

## Benchmark Outputs

Running `uv run mlkc benchmark` generates the following in `results/`:

| File | Description |
|------|-------------|
| `speed_benchmark.csv` | MHKC vs AES-128 encryption/decryption times across message lengths |
| `speed_benchmark.png` | Line graph comparing MHKC and AES-128 speed |
| `ocr_accuracy.csv` | OCR character recognition accuracy across zoom factors and matrix sizes |
| `ocr_accuracy_heatmap.png` | Heatmap of OCR accuracy (zoom factor vs matrix size) |
| `security_parameters.csv` | Combined probability P = P1 * P2 across parameter ranges |
| `security_surface.png` | 3D surface plot of log10(P) vs stencil pool size and subset size |
| `encrypted_matrix.png` | Example encrypted matrix with highlighted stencil positions |
| `secret_key.json` | Example secret key (MHKC private key + stencil key + permutation) |

## Authors

Implementation based on the research by **Anantharaman, G. & Ding, J.** (2025),
presented at SIGMAA BIG MathFest 2025.
