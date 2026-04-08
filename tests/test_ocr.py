"""Unit tests for the OCR camera simulator (ocr_camera.py)."""

import pytest
import numpy as np
from PIL import Image

from mlkc.ocr_camera import (
    render_matrix_image,
    zoom_in,
    direct_read_stencils,
    character_error_rate,
    word_error_rate,
    _bounding_box,
)
from mlkc.stencil import embed_message


class TestRenderMatrixImage:
    def test_returns_image(self):
        mat = np.array([["A", "B"], ["C", "D"]])
        img = render_matrix_image(mat)
        assert isinstance(img, Image.Image)

    def test_image_dimensions(self):
        mat = np.array([["X"] * 10] * 5)
        img = render_matrix_image(mat, font_size=20)
        assert img.width > 0
        assert img.height > 0

    def test_save_to_file(self, tmp_path):
        mat = np.array([["A", "B"], ["C", "D"]])
        path = tmp_path / "test.png"
        render_matrix_image(mat, filepath=path)
        assert path.exists()
        assert path.stat().st_size > 0

    def test_highlight_coords(self):
        mat = np.array([["A", "B"], ["C", "D"]])
        # Should not raise
        img = render_matrix_image(mat, highlight_coords=[(0, 0), (1, 1)])
        assert isinstance(img, Image.Image)


class TestZoomIn:
    def test_zoom_increases_size(self):
        mat = np.array([["A", "B", "C"], ["D", "E", "F"], ["G", "H", "I"]])
        img = render_matrix_image(mat, font_size=20)

        crop1 = zoom_in(img, 0, 0, 2, 2, zoom_factor=1.0, font_size=20)
        crop2 = zoom_in(img, 0, 0, 2, 2, zoom_factor=4.0, font_size=20)

        assert crop2.width > crop1.width
        assert crop2.height > crop1.height

    def test_zoom_returns_valid_image(self):
        mat = np.array([["A"] * 5] * 5)
        img = render_matrix_image(mat, font_size=20)
        zoomed = zoom_in(img, 1, 1, 2, 3, zoom_factor=2.0, font_size=20)
        assert isinstance(zoomed, Image.Image)
        assert zoomed.width > 0


class TestDirectRead:
    def test_reads_correct_chars(self):
        rng = np.random.default_rng(42)
        msg = list("HELLO")
        mat, key = embed_message(msg, rows=8, cols=8, rng=rng)

        chars = direct_read_stencils(mat, key.stencil_sets, key.g_mapping)
        # These are the permuted characters — we need to invert to compare
        from mlkc.stencil import apply_inverse_permutation
        recovered = apply_inverse_permutation(chars, key.permutation)
        assert recovered == msg


class TestBoundingBox:
    def test_single_point(self):
        r0, c0, h, w = _bounding_box([(3, 5)])
        assert (r0, c0, h, w) == (3, 5, 1, 1)

    def test_rectangle(self):
        coords = [(1, 2), (1, 4), (3, 2), (3, 4)]
        r0, c0, h, w = _bounding_box(coords)
        assert r0 == 1
        assert c0 == 2
        assert h == 3   # rows 1,2,3
        assert w == 3   # cols 2,3,4


class TestErrorRates:
    def test_cer_identical(self):
        assert character_error_rate("HELLO", "HELLO") == 0.0

    def test_cer_completely_wrong(self):
        cer = character_error_rate("ABC", "XYZ")
        assert cer > 0

    def test_cer_empty_reference(self):
        assert character_error_rate("", "") == 0.0
        assert character_error_rate("", "X") == 1.0

    def test_wer_identical(self):
        assert word_error_rate("hello world", "hello world") == 0.0

    def test_wer_one_word_wrong(self):
        wer = word_error_rate("hello world", "hello earth")
        assert wer == pytest.approx(0.5)
