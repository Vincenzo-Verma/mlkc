"""
Module 3 — OCR Camera Simulator.

Renders the stencil matrix as an image, simulates camera zoom into stencil
regions, and reads characters via OCR (pytesseract).

Reference:
    Anantharaman, G. & Ding, J. (2025). "A Camera Zoom-based Paper-Pencil Cipher
    Encryption Scheme atop Merkle-Hellman Knapsack Cryptosystem (Preliminary)."
    SIGMAA BIG MathFest 2025.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_CELL_W = 28          # width  of a character cell (pixels)
_CELL_H = 32          # height of a character cell (pixels)
_PAD_LEFT = 10        # left padding in the rendered image
_PAD_TOP = 10         # top  padding in the rendered image
_BG_COLOR = (255, 255, 255)       # white background
_TEXT_COLOR = (0, 0, 0)           # black text
_HIGHLIGHT_COLOR = (255, 220, 220)  # light red for stencil cells

# Preferred monospace fonts (tried in order)
_FONT_CANDIDATES = [
    "consola.ttf",        # Windows: Consolas
    "cour.ttf",           # Windows: Courier New
    "Consolas",
    "Courier New",
    "Courier",
    "DejaVu Sans Mono",
    "DejaVuSansMono.ttf",
    "Liberation Mono",
    "LiberationMono-Regular.ttf",
    "monospace",
]


def _load_font(size: int = 20) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Try to load a monospace TrueType font; fall back to default bitmap."""
    for name in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except (OSError, IOError):
            continue
    logger.warning("No TrueType monospace font found — using default bitmap font")
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Matrix → Image rendering
# ---------------------------------------------------------------------------

def render_matrix_image(
    matrix: np.ndarray,
    font_size: int = 20,
    highlight_coords: Sequence[tuple[int, int]] | None = None,
    filepath: str | Path | None = None,
) -> Image.Image:
    """Render the character matrix as a PNG image.

    Parameters
    ----------
    matrix : 2-D numpy array of single-character strings.
    font_size : int
        Controls rendered character size (simulates zoom level).
    highlight_coords : optional list of (row, col)
        If given, those cells get a coloured background (for debugging).
    filepath : optional path
        If given, save the image to disk.

    Returns
    -------
    PIL.Image.Image
    """
    rows, cols = matrix.shape
    cell_w = max(_CELL_W, font_size + 8)
    cell_h = max(_CELL_H, font_size + 12)

    img_w = _PAD_LEFT * 2 + cols * cell_w
    img_h = _PAD_TOP * 2 + rows * cell_h
    img = Image.new("RGB", (img_w, img_h), _BG_COLOR)
    draw = ImageDraw.Draw(img)
    font = _load_font(font_size)

    hl_set = set(highlight_coords) if highlight_coords else set()

    for r in range(rows):
        for c in range(cols):
            x = _PAD_LEFT + c * cell_w
            y = _PAD_TOP + r * cell_h

            # Optional highlight
            if (r, c) in hl_set:
                draw.rectangle(
                    [x, y, x + cell_w - 1, y + cell_h - 1],
                    fill=_HIGHLIGHT_COLOR,
                )

            ch = str(matrix[r, c])
            # Centre character in cell
            draw.text(
                (x + cell_w // 4, y + cell_h // 8),
                ch,
                fill=_TEXT_COLOR,
                font=font,
            )

    if filepath is not None:
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        img.save(str(filepath))
        logger.info("Saved matrix image to %s  (%dx%d px)", filepath, img_w, img_h)

    return img


# ---------------------------------------------------------------------------
# Zoom simulation
# ---------------------------------------------------------------------------

def zoom_in(
    image: Image.Image,
    row: int,
    col: int,
    height: int,
    width: int,
    zoom_factor: float = 2.0,
    font_size: int = 20,
) -> Image.Image:
    """Crop a region from the rendered matrix image and scale it up.

    Parameters
    ----------
    image : full matrix image (from render_matrix_image).
    row, col : top-left cell indices of the region.
    height, width : region size in cells.
    zoom_factor : scaling multiplier.
    font_size : must match the font_size used during rendering.

    Returns
    -------
    PIL.Image.Image — the zoomed-in crop.
    """
    cell_w = max(_CELL_W, font_size + 8)
    cell_h = max(_CELL_H, font_size + 12)

    x0 = _PAD_LEFT + col * cell_w
    y0 = _PAD_TOP + row * cell_h
    x1 = x0 + width * cell_w
    y1 = y0 + height * cell_h

    # Clamp to image boundaries
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(image.width, x1)
    y1 = min(image.height, y1)

    cropped = image.crop((x0, y0, x1, y1))

    if zoom_factor != 1.0:
        new_w = int(cropped.width * zoom_factor)
        new_h = int(cropped.height * zoom_factor)
        cropped = cropped.resize((new_w, new_h), Image.LANCZOS)

    return cropped


# ---------------------------------------------------------------------------
# Bounding-box helper
# ---------------------------------------------------------------------------

def _bounding_box(coords: list[tuple[int, int]]) -> tuple[int, int, int, int]:
    """Return (min_row, min_col, height, width) for a set of cell coordinates."""
    rs = [r for r, c in coords]
    cs = [c for r, c in coords]
    r0, r1 = min(rs), max(rs)
    c0, c1 = min(cs), max(cs)
    return r0, c0, r1 - r0 + 1, c1 - c0 + 1


# ---------------------------------------------------------------------------
# OCR reading
# ---------------------------------------------------------------------------

def _try_import_pytesseract():
    """Lazy import of pytesseract so the rest of the module works without it."""
    try:
        import pytesseract
        return pytesseract
    except ImportError:
        return None


def ocr_read_region(
    image: Image.Image,
    coords: list[tuple[int, int]],
    zoom_factor: float = 4.0,
    font_size: int = 20,
    max_retries: int = 2,
) -> str:
    """Use OCR to read characters at the given stencil coordinates.

    1. Compute bounding box of *coords*.
    2. Zoom into that region.
    3. Run pytesseract on the zoomed image.
    4. On poor results, retry with higher zoom.

    Returns the OCR-extracted string (whitespace stripped).
    """
    pytesseract = _try_import_pytesseract()
    if pytesseract is None:
        raise ImportError(
            "pytesseract is required for OCR. "
            "Install it: pip install pytesseract"
        )

    r0, c0, h, w = _bounding_box(coords)
    current_zoom = zoom_factor

    for attempt in range(max_retries + 1):
        zoomed = zoom_in(image, r0, c0, h, w, current_zoom, font_size)

        # Convert to grayscale for better OCR
        gray = zoomed.convert("L")

        # OCR config: single characters, uppercase, no dict
        custom_config = r"--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        raw = pytesseract.image_to_string(gray, config=custom_config)
        text = raw.strip().replace(" ", "").replace("\n", "")

        if text:
            return text

        # Retry with higher zoom
        current_zoom *= 2
        logger.warning(
            "OCR attempt %d yielded empty — retrying at zoom %.1f",
            attempt + 1, current_zoom,
        )

    logger.error("OCR failed after %d attempts", max_retries + 1)
    return ""


def ocr_read_all_stencils(
    image: Image.Image,
    stencil_sets: list[list[tuple[int, int]]],
    g_mapping: list[int],
    zoom_factor: float = 4.0,
    font_size: int = 20,
) -> list[str]:
    """Read characters from every stencil region via OCR.

    Returns a list of OCR strings — one per stencil set (in g_mapping order).
    """
    results: list[str] = []
    for si in g_mapping:
        text = ocr_read_region(
            image, stencil_sets[si], zoom_factor, font_size,
        )
        results.append(text)
    return results


# ---------------------------------------------------------------------------
# Direct (non-OCR) reading — for pipelines that bypass the camera step
# ---------------------------------------------------------------------------

def direct_read_stencils(
    matrix: np.ndarray,
    stencil_sets: list[list[tuple[int, int]]],
    g_mapping: list[int],
) -> list[str]:
    """Read characters directly from the matrix (no image/OCR).

    Useful as a ground-truth baseline or when pytesseract is unavailable.
    """
    chars: list[str] = []
    for si in g_mapping:
        for r, c in stencil_sets[si]:
            chars.append(str(matrix[r, c]))
    return chars


# ---------------------------------------------------------------------------
# Accuracy measurement
# ---------------------------------------------------------------------------

def character_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (CER) using edit distance.

    CER = edit_distance(ref, hyp) / len(ref)
    """
    if not reference:
        return 0.0 if not hypothesis else 1.0
    d = _levenshtein(reference, hypothesis)
    return d / len(reference)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER)."""
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    d = _levenshtein_seq(ref_words, hyp_words)
    return d / len(ref_words)


def _levenshtein(a: str, b: str) -> int:
    """Levenshtein (edit) distance between two strings."""
    if len(a) < len(b):
        return _levenshtein(b, a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1] + [0] * len(b)
        for j, cb in enumerate(b):
            cost = 0 if ca == cb else 1
            curr[j + 1] = min(curr[j] + 1, prev[j + 1] + 1, prev[j] + cost)
        prev = curr
    return prev[-1]


def _levenshtein_seq(a: list, b: list) -> int:
    """Levenshtein distance for sequences of tokens."""
    if len(a) < len(b):
        return _levenshtein_seq(b, a)
    prev = list(range(len(b) + 1))
    for i, ta in enumerate(a):
        curr = [i + 1] + [0] * len(b)
        for j, tb in enumerate(b):
            cost = 0 if ta == tb else 1
            curr[j + 1] = min(curr[j] + 1, prev[j + 1] + 1, prev[j] + cost)
        prev = curr
    return prev[-1]
