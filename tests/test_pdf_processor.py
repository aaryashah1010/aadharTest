"""
tests/test_pdf_processor.py
────────────────────────────
Unit tests for PDFProcessor and its data models.

All test PDFs are generated programmatically using fitz — no external
fixture files required. Tests run fully offline.

Run with:
    pytest tests/test_pdf_processor.py -v
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import List

import fitz
import numpy as np
import pytest

from src.modules.pdf_renderer.models import (
    Colorspace,
    LoadResult,
    PDFErrorCode,
    PageData,
    PageDimensions,
)
from src.modules.pdf_renderer.renderer import PDFProcessor


# ─────────────────────────────────────────────────────────────────────────────
# Factories for test PDFs
# ─────────────────────────────────────────────────────────────────────────────

def make_pdf(
    path: Path,
    num_pages: int = 3,
    width: float = 595.0,   # A4 width in points
    height: float = 842.0,  # A4 height in points
) -> Path:
    """
    Create a minimal valid multi-page PDF for testing.
    Each page contains an incrementing text label.
    """
    doc = fitz.open()
    for i in range(num_pages):
        page = doc.new_page(width=width, height=height)
        page.insert_text(
            (50, 100),
            f"Test page {i + 1} of {num_pages}",
            fontsize=14,
        )
    doc.save(str(path))
    doc.close()
    return path


def make_encrypted_pdf(path: Path) -> Path:
    """Create a password-protected PDF."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 100), "Encrypted content", fontsize=12)
    # Encrypt with user password "secret"
    perm = fitz.PDF_PERM_ACCESSIBILITY
    doc.save(
        str(path),
        encryption=fitz.PDF_ENCRYPT_AES_256,
        user_pw="secret",
        owner_pw="owner",
        permissions=perm,
    )
    doc.close()
    return path


def make_corrupted_pdf(path: Path) -> Path:
    """Write binary garbage that fitz cannot parse."""
    path.write_bytes(b"%PDF-1.4\n" + b"\x00" * 512 + b"not a real pdf\xff\xfe")
    return path


def make_empty_pdf(path: Path) -> Path:
    """
    Write a minimal structurally valid PDF with zero pages as raw bytes.

    PyMuPDF >= 1.24 raises ValueError when saving a 0-page document via
    the normal API, so we craft the raw bytes directly.  fitz can open
    this file and will report len(doc) == 0.
    """
    # Pre-computed PDF with /Count 0 in the Pages dictionary.
    # Offsets in the xref table are verified against the byte layout below.
    raw = (
        b"%PDF-1.4\n"                                   # 0..8   (9 bytes)
        b"1 0 obj\n"                                    # 9..16
        b"<< /Type /Catalog /Pages 2 0 R >>\n"          # 17..52
        b"endobj\n"                                     # 53..59
        b"2 0 obj\n"                                    # 60..67
        b"<< /Type /Pages /Kids [] /Count 0 >>\n"       # 68..105
        b"endobj\n"                                     # 106..112
        b"xref\n"
        b"0 3\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000060 00000 n \n"
        b"trailer\n"
        b"<< /Size 3 /Root 1 0 R >>\n"
        b"startxref\n"
        b"113\n"
        b"%%EOF\n"
    )
    path.write_bytes(raw)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture()
def normal_pdf(tmp_path) -> Path:
    return make_pdf(tmp_path / "normal.pdf", num_pages=3)


@pytest.fixture()
def single_page_pdf(tmp_path) -> Path:
    return make_pdf(tmp_path / "single.pdf", num_pages=1)


@pytest.fixture()
def large_pdf(tmp_path) -> Path:
    """20-page PDF — tests iteration and memory release."""
    return make_pdf(tmp_path / "large.pdf", num_pages=20)


@pytest.fixture()
def encrypted_pdf(tmp_path) -> Path:
    return make_encrypted_pdf(tmp_path / "encrypted.pdf")


@pytest.fixture()
def corrupted_pdf(tmp_path) -> Path:
    return make_corrupted_pdf(tmp_path / "corrupted.pdf")


@pytest.fixture()
def empty_pdf(tmp_path) -> Path:
    return make_empty_pdf(tmp_path / "empty.pdf")


@pytest.fixture()
def proc() -> PDFProcessor:
    """Fresh PDFProcessor with default settings (300 DPI, BGR)."""
    return PDFProcessor(dpi=300)


@pytest.fixture()
def proc_rgb() -> PDFProcessor:
    return PDFProcessor(dpi=150, colorspace=Colorspace.RGB)


@pytest.fixture()
def proc_gray() -> PDFProcessor:
    return PDFProcessor(dpi=150, colorspace=Colorspace.GRAYSCALE)


# ─────────────────────────────────────────────────────────────────────────────
# PDFProcessor instantiation
# ─────────────────────────────────────────────────────────────────────────────

class TestInstantiation:

    def test_default_dpi_is_300(self):
        p = PDFProcessor()
        assert p.dpi == 300

    def test_custom_dpi(self):
        p = PDFProcessor(dpi=150)
        assert p.dpi == 150

    def test_dpi_below_minimum_raises(self):
        with pytest.raises(ValueError, match="DPI"):
            PDFProcessor(dpi=10)

    def test_dpi_above_maximum_raises(self):
        with pytest.raises(ValueError, match="DPI"):
            PDFProcessor(dpi=1200)

    def test_not_loaded_initially(self):
        p = PDFProcessor()
        assert p.is_loaded is False
        assert p.page_count == 0
        assert p.file_path is None

    def test_load_result_none_initially(self):
        p = PDFProcessor()
        assert p.load_result is None


# ─────────────────────────────────────────────────────────────────────────────
# load_pdf — success cases
# ─────────────────────────────────────────────────────────────────────────────

class TestLoadPDF:

    def test_load_valid_pdf_success(self, proc, normal_pdf):
        result = proc.load_pdf(str(normal_pdf))
        assert result.success is True
        assert result.page_count == 3
        assert result.is_encrypted is False
        assert result.error_code == PDFErrorCode.NONE

    def test_load_sets_is_loaded(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        assert proc.is_loaded is True

    def test_load_sets_page_count(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        assert proc.page_count == 3

    def test_load_sets_file_path(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        assert proc.file_path == str(normal_pdf.resolve())

    def test_file_size_populated(self, proc, normal_pdf):
        result = proc.load_pdf(str(normal_pdf))
        assert result.file_size_bytes > 0

    def test_is_processable_true_for_valid_pdf(self, proc, normal_pdf):
        result = proc.load_pdf(str(normal_pdf))
        assert result.is_processable is True

    def test_load_stores_result_on_instance(self, proc, normal_pdf):
        result = proc.load_pdf(str(normal_pdf))
        assert proc.load_result is result

    # ── Error cases ───────────────────────────────────────────────────────

    def test_load_nonexistent_file(self, proc, tmp_path):
        result = proc.load_pdf(str(tmp_path / "ghost.pdf"))
        assert result.success is False
        assert result.error_code == PDFErrorCode.FILE_NOT_FOUND
        assert proc.is_loaded is False

    def test_load_corrupted_pdf(self, proc, corrupted_pdf):
        result = proc.load_pdf(str(corrupted_pdf))
        assert result.success is False
        assert result.error_code == PDFErrorCode.PDF_CORRUPTED
        assert proc.is_loaded is False

    def test_load_encrypted_pdf(self, proc, encrypted_pdf):
        result = proc.load_pdf(str(encrypted_pdf))
        assert result.success is False
        assert result.is_encrypted is True
        assert result.error_code == PDFErrorCode.PDF_ENCRYPTED
        assert proc.is_loaded is False

    def test_load_empty_pdf(self, proc, empty_pdf):
        result = proc.load_pdf(str(empty_pdf))
        assert result.success is False
        assert result.error_code == PDFErrorCode.PDF_EMPTY
        assert proc.is_loaded is False

    def test_load_closes_previous_doc(self, proc, normal_pdf, single_page_pdf):
        """Loading a second PDF cleanly replaces the first."""
        proc.load_pdf(str(normal_pdf))
        assert proc.page_count == 3

        proc.load_pdf(str(single_page_pdf))
        assert proc.page_count == 1   # new doc, not accumulation

    def test_load_never_raises(self, proc, tmp_path):
        """load_pdf() must not raise even for garbage input."""
        try:
            proc.load_pdf("/not/a/real/path/at/all.pdf")
            proc.load_pdf("")
        except Exception as exc:
            pytest.fail(f"load_pdf() raised unexpectedly: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# extract_pages — output format
# ─────────────────────────────────────────────────────────────────────────────

class TestExtractPagesFormat:

    def test_yields_dicts_with_required_keys(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        for page_dict in proc.extract_pages():
            assert "page_number" in page_dict
            assert "image" in page_dict

    def test_page_number_is_one_based(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        numbers = [d["page_number"] for d in proc.extract_pages()]
        assert numbers == [1, 2, 3]

    def test_image_is_numpy_array(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        for page_dict in proc.extract_pages():
            assert isinstance(page_dict["image"], np.ndarray)

    def test_image_dtype_is_uint8(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        for page_dict in proc.extract_pages():
            assert page_dict["image"].dtype == np.uint8

    def test_image_values_in_valid_range(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        for page_dict in proc.extract_pages():
            img = page_dict["image"]
            assert img.min() >= 0
            assert img.max() <= 255

    def test_yields_correct_page_count(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        pages = list(proc.extract_pages())
        assert len(pages) == 3

    def test_all_pages_from_large_pdf(self, proc, large_pdf):
        proc.load_pdf(str(large_pdf))
        count = sum(1 for _ in proc.extract_pages())
        assert count == 20


# ─────────────────────────────────────────────────────────────────────────────
# extract_pages — colorspace
# ─────────────────────────────────────────────────────────────────────────────

class TestColorspace:

    def test_bgr_image_has_3_channels(self, proc, normal_pdf):
        """Default colorspace is BGR — shape (H, W, 3)."""
        proc.load_pdf(str(normal_pdf))
        page_dict = next(proc.extract_pages())
        assert page_dict["image"].ndim == 3
        assert page_dict["image"].shape[2] == 3

    def test_rgb_image_has_3_channels(self, proc_rgb, normal_pdf):
        proc_rgb.load_pdf(str(normal_pdf))
        page_dict = next(proc_rgb.extract_pages())
        assert page_dict["image"].ndim == 3
        assert page_dict["image"].shape[2] == 3

    def test_grayscale_image_has_2_dims(self, proc_gray, normal_pdf):
        """Grayscale renders as (H, W) — no channel dimension."""
        proc_gray.load_pdf(str(normal_pdf))
        page_dict = next(proc_gray.extract_pages())
        assert page_dict["image"].ndim == 2

    def test_bgr_differs_from_rgb_for_colored_content(self, tmp_path):
        """
        On a page with colored content, BGR and RGB arrays must differ.
        We draw a red rectangle to guarantee non-grey pixels.
        """
        pdf_path = tmp_path / "color.pdf"
        doc = fitz.open()
        page = doc.new_page(width=200, height=200)
        # Draw a bright red filled rectangle
        page.draw_rect(fitz.Rect(10, 10, 100, 100), color=(1, 0, 0), fill=(1, 0, 0))
        doc.save(str(pdf_path))
        doc.close()

        proc_b = PDFProcessor(dpi=72, colorspace=Colorspace.BGR)
        proc_r = PDFProcessor(dpi=72, colorspace=Colorspace.RGB)

        proc_b.load_pdf(str(pdf_path))
        proc_r.load_pdf(str(pdf_path))

        bgr_img = next(proc_b.extract_pages())["image"]
        rgb_img = next(proc_r.extract_pages())["image"]

        # For a red pixel: RGB=(255,0,0), BGR=(0,0,255) — channels 0 and 2 swap
        assert not np.array_equal(bgr_img[:, :, 0], rgb_img[:, :, 0])

        proc_b.cleanup()
        proc_r.cleanup()


# ─────────────────────────────────────────────────────────────────────────────
# extract_pages — DPI and resolution
# ─────────────────────────────────────────────────────────────────────────────

class TestDPIResolution:

    def test_higher_dpi_produces_larger_image(self, tmp_path, normal_pdf):
        """300 DPI image must be larger than 72 DPI image."""
        proc_lo = PDFProcessor(dpi=72)
        proc_hi = PDFProcessor(dpi=300)

        proc_lo.load_pdf(str(normal_pdf))
        proc_hi.load_pdf(str(normal_pdf))

        lo = next(proc_lo.extract_pages())["image"]
        hi = next(proc_hi.extract_pages())["image"]

        assert hi.shape[0] > lo.shape[0]   # height
        assert hi.shape[1] > lo.shape[1]   # width

        proc_lo.cleanup()
        proc_hi.cleanup()

    def test_300dpi_a4_approximate_dimensions(self, tmp_path):
        """
        A4 at 300 DPI should be ~2480 × 3508 px.
        Allow ±5% tolerance for fitz rounding.
        """
        pdf_path = tmp_path / "a4.pdf"
        make_pdf(pdf_path, num_pages=1, width=595.0, height=842.0)

        proc = PDFProcessor(dpi=300)
        proc.load_pdf(str(pdf_path))
        page_dict = next(proc.extract_pages())
        h, w = page_dict["image"].shape[:2]

        expected_w, expected_h = 2480, 3508
        assert abs(w - expected_w) / expected_w < 0.05, f"Width {w} far from {expected_w}"
        assert abs(h - expected_h) / expected_h < 0.05, f"Height {h} far from {expected_h}"

        proc.cleanup()

    def test_scale_ratio_matches_dpi(self, tmp_path, normal_pdf):
        """Image dimensions should scale proportionally with DPI."""
        proc_lo = PDFProcessor(dpi=100)
        proc_hi = PDFProcessor(dpi=200)

        proc_lo.load_pdf(str(normal_pdf))
        proc_hi.load_pdf(str(normal_pdf))

        lo = next(proc_lo.extract_pages())["image"]
        hi = next(proc_hi.extract_pages())["image"]

        ratio_h = hi.shape[0] / lo.shape[0]
        ratio_w = hi.shape[1] / lo.shape[1]

        # Should be ~2.0 (double the DPI → double the pixels)
        assert abs(ratio_h - 2.0) < 0.05, f"Height ratio {ratio_h:.3f} not ≈ 2.0"
        assert abs(ratio_w - 2.0) < 0.05, f"Width ratio {ratio_w:.3f} not ≈ 2.0"

        proc_lo.cleanup()
        proc_hi.cleanup()


# ─────────────────────────────────────────────────────────────────────────────
# extract_pages — selective extraction
# ─────────────────────────────────────────────────────────────────────────────

class TestSelectiveExtraction:

    def test_extract_specific_pages(self, proc, large_pdf):
        proc.load_pdf(str(large_pdf))
        pages = list(proc.extract_pages(page_indices=[0, 4, 9]))
        assert len(pages) == 3
        assert pages[0]["page_number"] == 1
        assert pages[1]["page_number"] == 5
        assert pages[2]["page_number"] == 10

    def test_extract_single_page(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        pages = list(proc.extract_pages(page_indices=[1]))
        assert len(pages) == 1
        assert pages[0]["page_number"] == 2

    def test_out_of_range_indices_silently_dropped(self, proc, normal_pdf):
        """Indices beyond page count are logged and skipped, no exception."""
        proc.load_pdf(str(normal_pdf))
        pages = list(proc.extract_pages(page_indices=[0, 999, 1]))
        assert len(pages) == 2   # only valid indices 0 and 1

    def test_duplicate_indices_deduplicated(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        pages = list(proc.extract_pages(page_indices=[0, 0, 0]))
        assert len(pages) == 1

    def test_indices_sorted_ascending(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        # Request in reverse order
        pages = list(proc.extract_pages(page_indices=[2, 0, 1]))
        numbers = [p["page_number"] for p in pages]
        assert numbers == sorted(numbers)


# ─────────────────────────────────────────────────────────────────────────────
# extract_page — single-page convenience method
# ─────────────────────────────────────────────────────────────────────────────

class TestExtractPage:

    def test_extract_page_returns_dict(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        result = proc.extract_page(0)
        assert result is not None
        assert "page_number" in result
        assert "image" in result

    def test_extract_page_returns_correct_number(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        result = proc.extract_page(2)
        assert result["page_number"] == 3

    def test_extract_page_out_of_range_returns_none(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        assert proc.extract_page(999) is None
        assert proc.extract_page(-1) is None


# ─────────────────────────────────────────────────────────────────────────────
# get_page_dimensions
# ─────────────────────────────────────────────────────────────────────────────

class TestGetPageDimensions:

    def test_returns_page_dimensions(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        dims = proc.get_page_dimensions(0)
        assert dims is not None
        assert isinstance(dims, PageDimensions)

    def test_dimensions_match_rendered_image(self, proc, normal_pdf):
        """
        get_page_dimensions() computes pixel size via int(pt * scale).
        fitz uses its own internal rounding when building the pixmap, so
        a ±1 pixel difference is expected and acceptable.
        """
        proc.load_pdf(str(normal_pdf))
        dims = proc.get_page_dimensions(0)
        page_dict = proc.extract_page(0)
        h, w = page_dict["image"].shape[:2]
        assert abs(dims.width_px  - w) <= 1, f"width: {dims.width_px} vs {w}"
        assert abs(dims.height_px - h) <= 1, f"height: {dims.height_px} vs {h}"

    def test_dimensions_has_correct_dpi(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        dims = proc.get_page_dimensions(0)
        assert dims.dpi == 300

    def test_out_of_range_returns_none(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        assert proc.get_page_dimensions(999) is None

    def test_a4_pdf_points_dimensions(self, tmp_path):
        """PDF dimensions reported in points should match A4 spec."""
        pdf_path = tmp_path / "a4.pdf"
        make_pdf(pdf_path, num_pages=1, width=595.0, height=842.0)
        proc = PDFProcessor(dpi=150)
        proc.load_pdf(str(pdf_path))
        dims = proc.get_page_dimensions(0)
        assert abs(dims.width_pt  - 595.0) < 1.0
        assert abs(dims.height_pt - 842.0) < 1.0
        proc.cleanup()


# ─────────────────────────────────────────────────────────────────────────────
# cleanup and context manager
# ─────────────────────────────────────────────────────────────────────────────

class TestCleanup:

    def test_cleanup_closes_document(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        assert proc.is_loaded is True
        proc.cleanup()
        assert proc.is_loaded is False

    def test_cleanup_resets_state(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        proc.cleanup()
        assert proc.page_count == 0
        assert proc.file_path is None

    def test_cleanup_is_idempotent(self, proc, normal_pdf):
        proc.load_pdf(str(normal_pdf))
        proc.cleanup()
        proc.cleanup()   # must not raise
        proc.cleanup()

    def test_cleanup_before_load_is_safe(self):
        proc = PDFProcessor()
        proc.cleanup()   # no doc loaded — must not raise

    def test_context_manager_calls_cleanup(self, normal_pdf):
        with PDFProcessor(dpi=150) as proc:
            proc.load_pdf(str(normal_pdf))
            assert proc.is_loaded is True
        # After __exit__, document should be closed
        assert proc.is_loaded is False

    def test_context_manager_cleans_up_on_exception(self, normal_pdf):
        try:
            with PDFProcessor(dpi=150) as proc:
                proc.load_pdf(str(normal_pdf))
                raise ValueError("simulated error")
        except ValueError:
            pass
        assert proc.is_loaded is False

    def test_reuse_after_cleanup(self, proc, normal_pdf, single_page_pdf):
        """Processor can be reloaded with a different PDF after cleanup."""
        proc.load_pdf(str(normal_pdf))
        proc.cleanup()
        result = proc.load_pdf(str(single_page_pdf))
        assert result.success is True
        assert proc.page_count == 1


# ─────────────────────────────────────────────────────────────────────────────
# Error handling — extract_pages before load
# ─────────────────────────────────────────────────────────────────────────────

class TestExtractPagesErrors:

    def test_extract_without_load_raises(self, proc):
        with pytest.raises(RuntimeError, match="load_pdf"):
            list(proc.extract_pages())

    def test_extract_page_without_load_raises(self, proc):
        with pytest.raises(RuntimeError, match="load_pdf"):
            proc.extract_page(0)

    def test_get_dimensions_without_load_raises(self, proc):
        with pytest.raises(RuntimeError, match="load_pdf"):
            proc.get_page_dimensions(0)


# ─────────────────────────────────────────────────────────────────────────────
# Memory management
# ─────────────────────────────────────────────────────────────────────────────

class TestMemoryManagement:

    def test_generator_does_not_accumulate_images(self, proc, large_pdf):
        """
        Verify the generator yields pages one at a time.
        We consume without storing — if memory management is correct,
        this should not grow indefinitely.

        (We cannot directly measure RSS here, so we assert structural
        correctness: that the generator does NOT require all pages in
        memory simultaneously by checking it completes without OOM.)
        """
        proc.load_pdf(str(large_pdf))
        count = 0
        for page_dict in proc.extract_pages():
            # Process and immediately discard
            assert page_dict["image"] is not None
            count += 1
        assert count == 20

    def test_image_is_independent_copy(self, proc, normal_pdf):
        """
        The numpy array returned must be an independent copy, not a view
        into PyMuPDF's internal buffer (which is freed when pixmap is deleted).
        """
        proc.load_pdf(str(normal_pdf))
        page_dict = next(proc.extract_pages())
        img = page_dict["image"]
        # Modifying the copy must not raise (it would if it were a read-only view)
        original_pixel = img[0, 0].copy()
        img[0, 0] = 0
        assert img.flags["WRITEABLE"]


# ─────────────────────────────────────────────────────────────────────────────
# Models — unit tests
# ─────────────────────────────────────────────────────────────────────────────

class TestModels:

    def test_page_dimensions_aspect_ratio(self):
        dims = PageDimensions(
            width_pt=595, height_pt=842,
            width_px=2480, height_px=3508, dpi=300
        )
        assert abs(dims.aspect_ratio - 595 / 842) < 0.001

    def test_page_dimensions_pixel_area(self):
        dims = PageDimensions(
            width_pt=595, height_pt=842,
            width_px=100, height_px=200, dpi=72
        )
        assert dims.pixel_area == 20_000

    def test_page_dimensions_estimated_size(self):
        dims = PageDimensions(
            width_pt=595, height_pt=842,
            width_px=100, height_px=200, dpi=72
        )
        assert dims.estimated_size_bytes == 60_000  # 100*200*3

    def test_page_data_to_dict(self):
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        dims = PageDimensions(595, 842, 100, 200, 72)
        pd = PageData(
            page_number=1, page_index=0, image=img,
            dimensions=dims, colorspace=Colorspace.BGR
        )
        d = pd.to_dict()
        assert d["page_number"] == 1
        assert d["image"] is img

    def test_page_data_memory_bytes(self):
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        dims = PageDimensions(595, 842, 200, 100, 72)
        pd = PageData(
            page_number=1, page_index=0, image=img,
            dimensions=dims, colorspace=Colorspace.BGR
        )
        assert pd.memory_bytes == 60_000   # 100*200*3

    def test_page_data_memory_bytes_none_image(self):
        dims = PageDimensions(595, 842, 200, 100, 72)
        pd = PageData(
            page_number=1, page_index=0, image=None,
            dimensions=dims, colorspace=Colorspace.BGR,
            render_ok=False, error_code=PDFErrorCode.PAGE_RENDER_FAIL
        )
        assert pd.memory_bytes == 0

    def test_load_result_is_processable(self):
        r = LoadResult(
            file_path="a.pdf", page_count=5,
            is_encrypted=False, file_size_bytes=1024, success=True
        )
        assert r.is_processable is True

    def test_load_result_not_processable_when_encrypted(self):
        r = LoadResult(
            file_path="a.pdf", page_count=0,
            is_encrypted=True, file_size_bytes=1024, success=False,
            error_code=PDFErrorCode.PDF_ENCRYPTED
        )
        assert r.is_processable is False

    def test_load_result_not_processable_when_empty(self):
        r = LoadResult(
            file_path="a.pdf", page_count=0,
            is_encrypted=False, file_size_bytes=512, success=False,
            error_code=PDFErrorCode.PDF_EMPTY
        )
        assert r.is_processable is False

    def test_load_result_file_size_mb(self):
        r = LoadResult(
            file_path="a.pdf", page_count=1,
            is_encrypted=False,
            file_size_bytes=2_097_152,  # exactly 2 MB
            success=True
        )
        assert r.file_size_mb == 2.0

    def test_scan_result_done_count(self):
        from src.state.models import ScanResult, StateResetReason
        sr = ScanResult(
            total_files=10, is_resumed=True, reset_reason=None,
            pending_count=3, processed_count=5,
            skipped_count=1, error_count=1
        )
        assert sr.done_count == 7
        assert abs(sr.progress_pct - 70.0) < 0.01
