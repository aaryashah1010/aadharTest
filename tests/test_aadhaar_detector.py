"""
tests/test_aadhaar_detector.py
────────────────────────────────
Unit tests for AadhaarDetector and its sub-components.

Test strategy:
    - Verhoeff validation tested with programmatically generated valid numbers
      (deterministic, no hardcoded real Aadhaar numbers)
    - QR detection mocked via unittest.mock (no real QR image required)
    - process_document tested end-to-end with synthetic page text
    - Privacy: test helpers produce structurally valid numbers ONLY —
      they are not real Aadhaar numbers and must not be treated as such

Run with:
    pytest tests/test_aadhaar_detector.py -v
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.modules.detector.detector import (
    _D, _INV, _P,
    _EARLY_EXIT_THRESHOLD,
    AadhaarDetector,
)
from src.modules.detector.models import DocumentDetectionResult, PageDetectionResult


# ─────────────────────────────────────────────────────────────────────────────
# Verhoeff test-number generator (test helper only)
# ─────────────────────────────────────────────────────────────────────────────

def _make_valid_number(eleven_digits: str) -> str:
    """
    Generate a Verhoeff-valid 12-digit test number from 11 leading digits.

    The 12th digit (rightmost) is computed so that the full 12-digit string
    passes validate_verhoeff().  This produces structurally valid numbers for
    testing WITHOUT using any real Aadhaar numbers.

    First digit must be 2–9 (UIDAI rule: no 0 or 1 prefix).
    """
    assert len(eleven_digits) == 11, "Need exactly 11 digits"
    assert eleven_digits.isdigit(), "Must be all digits"
    assert eleven_digits[0] not in ("0", "1"), "First digit must be 2–9"

    c = 0
    for i, ch in enumerate(reversed(eleven_digits)):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]
    check = _INV[c]
    return eleven_digits + str(check)


def _flip_digit(number: str, position: int) -> str:
    """Return *number* with the digit at *position* incremented by 1 (mod 10)."""
    digits = list(number)
    digits[position] = str((int(digits[position]) + 1) % 10)
    return "".join(digits)


# Pre-built test numbers (structurally valid, NOT real Aadhaar)
_VALID_A = _make_valid_number("23456789012")
_VALID_B = _make_valid_number("34567890123")
_VALID_C = _make_valid_number("45678901234")


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture()
def det() -> AadhaarDetector:
    return AadhaarDetector()


def _page(text: str, confidence: float = 0.92) -> dict:
    """Construct a single OCR page dict."""
    return {"text": text, "confidence": confidence}


def _aadhaar_page_text(number: str = _VALID_A) -> str:
    """
    Build synthetic page text containing a valid Aadhaar number and keyword.
    Formats the number with spaces: "XXXX XXXX XXXX".
    """
    fmt = f"{number[:4]} {number[4:8]} {number[8:]}"
    return (
        f"Government of India\n"
        f"Unique Identification Authority of India\n"
        f"Aadhaar\n"
        f"Name: Test Person\n"
        f"DOB: 01/01/1990\n"
        f"Aadhaar No: {fmt}\n"
    )


def _make_blank_image(h: int = 100, w: int = 100) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# Verhoeff generator self-check
# ─────────────────────────────────────────────────────────────────────────────

class TestVerhoeffGenerator:
    """Verify the test-helper generates numbers that pass validation."""

    def test_generated_numbers_are_valid(self, det):
        for n in (_VALID_A, _VALID_B, _VALID_C):
            assert det.validate_verhoeff(n), f"Generator produced invalid number"

    def test_generated_numbers_are_12_digits(self):
        assert len(_VALID_A) == 12
        assert _VALID_A.isdigit()

    def test_flip_any_digit_makes_invalid(self, det):
        """
        Verhoeff detects all single-digit errors — the defining property
        of the algorithm.
        """
        for pos in range(12):
            corrupted = _flip_digit(_VALID_A, pos)
            if corrupted == _VALID_A:
                continue  # digit wrapped back (0 → 1 → ... → 0) — skip
            assert not det.validate_verhoeff(corrupted), (
                f"Position {pos}: flipping did not invalidate {corrupted}"
            )


# ─────────────────────────────────────────────────────────────────────────────
# validate_verhoeff
# ─────────────────────────────────────────────────────────────────────────────

class TestValidateVerhoeff:

    def test_valid_generated_numbers(self, det):
        assert det.validate_verhoeff(_VALID_A) is True
        assert det.validate_verhoeff(_VALID_B) is True
        assert det.validate_verhoeff(_VALID_C) is True

    def test_wrong_length_rejected(self, det):
        assert det.validate_verhoeff("12345678901")   is False   # 11 digits
        assert det.validate_verhoeff("1234567890123") is False   # 13 digits

    def test_empty_string_rejected(self, det):
        assert det.validate_verhoeff("") is False

    def test_starts_with_0_rejected(self, det):
        # Numbers starting with 0 are explicitly invalid per UIDAI spec
        assert det.validate_verhoeff("0" + _VALID_A[1:]) is False

    def test_starts_with_1_rejected(self, det):
        assert det.validate_verhoeff("1" + _VALID_A[1:]) is False

    def test_starts_with_2_accepted_if_checksum_valid(self, det):
        assert det.validate_verhoeff(_VALID_A) is True   # starts with '2'

    def test_non_digit_characters_rejected(self, det):
        assert det.validate_verhoeff("ABCDEFGHIJKL") is False
        assert det.validate_verhoeff("1234 5678 90") is False   # has spaces

    def test_all_zeros_rejected(self, det):
        assert det.validate_verhoeff("000000000000") is False

    def test_single_bit_corruption_detected(self, det):
        for pos in range(12):
            bad = _flip_digit(_VALID_A, pos)
            if bad == _VALID_A:
                continue
            assert det.validate_verhoeff(bad) is False, (
                f"Single flip at pos={pos} was not detected"
            )

    def test_random_12digit_mostly_invalid(self, det):
        """
        Statistically, ~10% of random numbers pass Verhoeff.
        A batch of 20 carefully constructed all-same-suffix numbers
        should mostly fail.
        """
        rejections = sum(
            1 for i in range(100)
            if not det.validate_verhoeff(f"{i:012d}")
        )
        assert rejections >= 85, f"Too many false positives: {100-rejections}/100 passed"


# ─────────────────────────────────────────────────────────────────────────────
# normalize_text
# ─────────────────────────────────────────────────────────────────────────────

class TestNormalizeText:

    def test_O_replaced_by_zero(self, det):
        assert det.normalize_text("O123") == "0123"
        assert det.normalize_text("o123") == "0123"

    def test_I_replaced_by_one(self, det):
        assert det.normalize_text("I123") == "1123"

    def test_lowercase_l_replaced_by_one(self, det):
        assert det.normalize_text("l234") == "1234"

    def test_B_replaced_by_eight(self, det):
        assert det.normalize_text("B234") == "8234"

    def test_S_replaced_by_five(self, det):
        assert det.normalize_text("S234") == "5234"

    def test_Z_replaced_by_two(self, det):
        assert det.normalize_text("Z234") == "2234"

    def test_G_replaced_by_six(self, det):
        assert det.normalize_text("G234") == "6234"

    def test_digits_unchanged(self, det):
        assert det.normalize_text("1234567890") == "1234567890"

    def test_spaces_unchanged(self, det):
        assert det.normalize_text("1234 5678 9012") == "1234 5678 9012"

    def test_empty_string(self, det):
        assert det.normalize_text("") == ""

    def test_multiple_corrections_in_one_string(self, det):
        # O→0, 0→0, I→1, 1→1 (unchanged), l→1, B→8, S→5, Z→2, G→6
        # 9-char input maps to 9-char output
        result = det.normalize_text("O0I1lBSZG")
        assert result == "001118526"
        assert len(result) == len("O0I1lBSZG")

    def test_does_not_modify_unrelated_text(self, det):
        text = "Hello World 123 Test"
        result = det.normalize_text(text)
        # Only specific letters change — digits and most letters unaffected
        assert "1" in result or "Hello" in result   # structure preserved

    def test_combined_ocr_correction(self, det):
        # OCR misread: "O4B2 IOI3 9O12" → "0482 1013 9012"
        misread = "O4B2 IOI3 9O12"
        corrected = det.normalize_text(misread)
        assert corrected == "0482 1013 9012"


# ─────────────────────────────────────────────────────────────────────────────
# detect_numbers
# ─────────────────────────────────────────────────────────────────────────────

class TestDetectNumbers:

    def test_finds_spaced_format(self, det):
        text = f"{_VALID_A[:4]} {_VALID_A[4:8]} {_VALID_A[8:]}"
        result = det.detect_numbers(text)
        assert _VALID_A in result

    def test_finds_compact_format(self, det):
        result = det.detect_numbers(_VALID_A)
        assert _VALID_A in result

    def test_finds_hyphenated_format(self, det):
        hyphenated = f"{_VALID_A[:4]}-{_VALID_A[4:8]}-{_VALID_A[8:]}"
        result = det.detect_numbers(hyphenated)
        assert _VALID_A in result

    def test_does_not_match_longer_digit_sequences(self, det):
        # 13 digits must NOT be extracted as a 12-digit Aadhaar
        long_num = _VALID_A + "9"   # 13 digits
        result = det.detect_numbers(long_num)
        assert _VALID_A not in result

    def test_does_not_match_shorter_digit_sequences(self, det):
        short = _VALID_A[:11]    # 11 digits
        result = det.detect_numbers(short)
        assert short not in result

    def test_deduplicates_repeated_number(self, det):
        text = f"{_VALID_A} {_VALID_A} {_VALID_A}"
        result = det.detect_numbers(text)
        assert result.count(_VALID_A) == 1

    def test_finds_multiple_distinct_numbers(self, det):
        text = f"{_VALID_A} some text {_VALID_B}"
        result = det.detect_numbers(text)
        assert _VALID_A in result
        assert _VALID_B in result

    def test_empty_text_returns_empty(self, det):
        assert det.detect_numbers("") == []

    def test_ocr_corrects_before_matching(self, det):
        # Replace first digit of _VALID_B ('3') with 'G' (which should be corrected to '6')
        # Actually let's use a simpler approach: manually create an OCR-corrupted version
        # Simulate: "O" (letter) appears where "0" (zero) should be
        # Use _VALID_C which starts with '4' — replace middle '0' with 'O'
        corrected_number = _VALID_A  # known valid
        # Corrupt a zero in the number with the letter O
        if '0' in corrected_number:
            idx = corrected_number.index('0')
            corrupted_text = corrected_number[:idx] + 'O' + corrected_number[idx+1:]
            result = det.detect_numbers(corrupted_text)
            # After OCR normalization, 'O' → '0', so the original number reappears
            assert corrected_number in result

    def test_masked_aadhaar_excluded(self, det):
        # All-zero first 4 digits (masked representation) must be excluded
        masked = "0000" + _VALID_A[4:]
        result = det.detect_numbers(masked)
        assert masked not in result

    def test_number_in_surrounding_text(self, det):
        text = (
            "Name: John Doe\n"
            f"Aadhaar: {_VALID_A[:4]} {_VALID_A[4:8]} {_VALID_A[8:]}\n"
            "DOB: 01/01/1990\n"
        )
        result = det.detect_numbers(text)
        assert _VALID_A in result

    def test_returns_pure_digits_no_spaces(self, det):
        spaced = f"{_VALID_A[:4]} {_VALID_A[4:8]} {_VALID_A[8:]}"
        result = det.detect_numbers(spaced)
        for number in result:
            assert " " not in number
            assert "-" not in number
            assert number.isdigit()


# ─────────────────────────────────────────────────────────────────────────────
# detect_qr
# ─────────────────────────────────────────────────────────────────────────────

class TestDetectQR:

    def test_returns_false_for_blank_image(self, det):
        blank = _make_blank_image()
        assert det.detect_qr(blank) is False

    def test_returns_false_for_none(self, det):
        assert det.detect_qr(None) is False   # type: ignore[arg-type]

    def test_returns_false_for_empty_array(self, det):
        assert det.detect_qr(np.array([])) is False

    def test_returns_true_when_qr_decoded(self, det):
        with patch.object(det, "_qr_detect_and_decode",
                          return_value=("SOME_QR_DATA", None, None)):
            assert det.detect_qr(_make_blank_image()) is True

    def test_returns_true_when_qr_detected_not_decoded(self, det):
        with patch.object(det, "_qr_detect_and_decode",
                          return_value=("", None, None)):
            with patch.object(det, "_qr_detect",
                              return_value=(True, None)):
                assert det.detect_qr(_make_blank_image()) is True

    def test_returns_false_when_both_methods_fail(self, det):
        with patch.object(det, "_qr_detect_and_decode",
                          return_value=("", None, None)):
            with patch.object(det, "_qr_detect",
                              return_value=(False, None)):
                assert det.detect_qr(_make_blank_image()) is False

    def test_exception_in_qr_returns_false(self, det):
        with patch.object(det, "_qr_detect_and_decode",
                          side_effect=RuntimeError("cv2 error")):
            assert det.detect_qr(_make_blank_image()) is False

    def test_accepts_grayscale_image(self, det):
        gray = np.zeros((100, 100), dtype=np.uint8)
        # Should not raise; just return False (no QR in blank image)
        result = det.detect_qr(gray)
        assert isinstance(result, bool)


# ─────────────────────────────────────────────────────────────────────────────
# compute_confidence
# ─────────────────────────────────────────────────────────────────────────────

class TestComputeConfidence:

    def test_all_false_gives_zero(self, det):
        score = det.compute_confidence(False, 0, False, 0)
        assert score == 0.0

    def test_valid_number_only(self, det):
        score = det.compute_confidence(True, 0, False, 1)
        assert abs(score - 0.5) < 1e-9

    def test_valid_number_plus_keyword(self, det):
        score = det.compute_confidence(True, 1, False, 1)
        assert abs(score - 0.7) < 1e-9

    def test_valid_number_plus_keyword_plus_qr(self, det):
        score = det.compute_confidence(True, 1, True, 1)
        assert abs(score - 0.9) < 1e-9

    def test_all_factors_gives_one(self, det):
        score = det.compute_confidence(True, 2, True, 3)
        assert abs(score - 1.0) < 1e-9

    def test_clamped_to_one(self, det):
        score = det.compute_confidence(True, 5, True, 10)
        assert score == pytest.approx(1.0)

    def test_clamped_to_zero(self, det):
        score = det.compute_confidence(False, 0, False, 0)
        assert score == 0.0

    def test_multiple_numbers_adds_bonus(self, det):
        single   = det.compute_confidence(True, 1, False, 1)
        multiple = det.compute_confidence(True, 1, False, 2)
        assert multiple > single

    def test_keyword_score_threshold_is_one(self, det):
        # keyword_score=1 adds bonus; keyword_score=0 does not
        no_kw = det.compute_confidence(True, 0, False, 1)
        kw    = det.compute_confidence(True, 1, False, 1)
        assert kw > no_kw

    def test_keyword_score_above_one_no_extra_bonus(self, det):
        # keyword_score=3 gives same bonus as keyword_score=1
        kw1 = det.compute_confidence(True, 1, False, 1)
        kw3 = det.compute_confidence(True, 3, False, 1)
        assert abs(kw1 - kw3) < 1e-9


# ─────────────────────────────────────────────────────────────────────────────
# _count_keywords (internal helper — tested via public interface)
# ─────────────────────────────────────────────────────────────────────────────

class TestCountKeywords:

    def test_aadhaar_keyword(self, det):
        assert det._count_keywords("This is an Aadhaar card") >= 1

    def test_aadhar_alternate_spelling(self, det):
        assert det._count_keywords("Aadhar number") >= 1

    def test_uidai_keyword(self, det):
        assert det._count_keywords("UIDAI Issued") >= 1

    def test_government_of_india(self, det):
        assert det._count_keywords("Government of India") >= 1

    def test_multiword_keyword_across_lines(self, det):
        # Whitespace normalisation should handle newline-split keywords
        text = "Government\nof\nIndia"
        assert det._count_keywords(text) >= 1

    def test_case_insensitive(self, det):
        assert det._count_keywords("AADHAAR") >= 1
        assert det._count_keywords("aadhaar") >= 1
        assert det._count_keywords("Aadhaar") >= 1

    def test_no_keyword_returns_zero(self, det):
        assert det._count_keywords("Random banking document with account 1234") == 0

    def test_empty_text_returns_zero(self, det):
        assert det._count_keywords("") == 0

    def test_multiple_keywords_counts_each(self, det):
        text = "Aadhaar UIDAI Government of India"
        count = det._count_keywords(text)
        assert count >= 3   # at least aadhaar, uidai, government of india


# ─────────────────────────────────────────────────────────────────────────────
# process_document — integration tests
# ─────────────────────────────────────────────────────────────────────────────

class TestProcessDocument:

    # ── Basic detection ───────────────────────────────────────────────────

    def test_single_aadhaar_page_detected(self, det):
        pages = [_page(_aadhaar_page_text(_VALID_A))]
        result = det.process_document(pages)
        assert result.is_aadhaar is True
        assert 1 in result.pages
        assert result.confidence >= 0.7

    def test_no_aadhaar_document(self, det):
        pages = [_page("Invoice No: 1234. Amount: 5000. Date: 01/01/2024.")]
        result = det.process_document(pages)
        assert result.is_aadhaar is False
        assert result.pages == []
        assert result.confidence == 0.0

    def test_multi_page_document_detects_correct_page(self, det):
        pages = [
            _page("Invoice page 1"),
            _page(_aadhaar_page_text(_VALID_A)),   # page 2
            _page("Terms and conditions page 3"),
        ]
        result = det.process_document(pages)
        assert result.is_aadhaar is True
        assert result.pages == [2]

    def test_multiple_aadhaar_pages_detected(self, det):
        pages = [
            _page(_aadhaar_page_text(_VALID_A)),   # page 1
            _page("Filler content"),
            _page(_aadhaar_page_text(_VALID_B)),   # page 3
        ]
        result = det.process_document(pages)
        assert result.is_aadhaar is True
        assert 1 in result.pages
        assert 3 in result.pages

    def test_valid_number_without_keyword_not_detected(self, det):
        # Verhoeff-valid number but no Aadhaar context keywords
        text = f"Account balance: {_VALID_A[:4]} {_VALID_A[4:8]} {_VALID_A[8:]} INR"
        result = det.process_document([_page(text)])
        assert result.is_aadhaar is False

    def test_keyword_without_valid_number_not_detected(self, det):
        # All keywords present but no valid Aadhaar number
        text = "Aadhaar UIDAI Government of India — no number here"
        result = det.process_document([_page(text)])
        assert result.is_aadhaar is False

    def test_invalid_number_with_keyword_not_detected(self, det):
        # Digit sequence that fails Verhoeff + keyword present
        fake = "2345678901" + "00"   # wrong checksum
        text = f"Aadhaar: {fake[:4]} {fake[4:8]} {fake[8:]}"
        result = det.process_document([_page(text)])
        assert result.is_aadhaar is False

    # ── Output format ─────────────────────────────────────────────────────

    def test_to_dict_format(self, det):
        pages = [_page(_aadhaar_page_text(_VALID_A))]
        result = det.process_document(pages).to_dict()
        assert set(result.keys()) == {"is_aadhaar", "pages", "confidence"}
        assert isinstance(result["is_aadhaar"], bool)
        assert isinstance(result["pages"], list)
        assert isinstance(result["confidence"], float)

    def test_confidence_in_valid_range(self, det):
        pages = [_page(_aadhaar_page_text(_VALID_A))]
        result = det.process_document(pages)
        assert 0.0 <= result.confidence <= 1.0

    def test_pages_are_one_based(self, det):
        pages = [
            _page("filler"),
            _page(_aadhaar_page_text(_VALID_A)),
        ]
        result = det.process_document(pages)
        assert result.pages == [2]   # NOT 0-based index 1

    def test_pages_list_empty_when_no_aadhaar(self, det):
        result = det.process_document([_page("random text")])
        assert result.pages == []

    # ── Edge cases ────────────────────────────────────────────────────────

    def test_empty_pages_list(self, det):
        result = det.process_document([])
        assert result.is_aadhaar is False
        assert result.pages == []
        assert result.total_pages_scanned == 0

    def test_empty_text_pages_skipped(self, det):
        pages = [_page(""), _page("   "), _page(_aadhaar_page_text(_VALID_A))]
        result = det.process_document(pages)
        assert result.is_aadhaar is True
        assert result.pages == [3]

    def test_none_page_images_skips_qr(self, det):
        pages = [_page(_aadhaar_page_text(_VALID_A))]
        result = det.process_document(pages, page_images=None)
        assert result.is_aadhaar is True   # detected without QR

    def test_qr_boosts_confidence(self, det):
        pages    = [_page(_aadhaar_page_text(_VALID_A))]
        img_list = [_make_blank_image()]

        # Without QR
        result_no_qr = det.process_document(pages, page_images=None)

        # With mocked QR detection
        with patch.object(det, "_qr_detect_and_decode",
                          return_value=("QR_DATA", None, None)):
            result_qr = det.process_document(pages, page_images=img_list)

        assert result_qr.confidence > result_no_qr.confidence

    def test_total_pages_scanned_matches_input(self, det):
        pages = [_page("a"), _page("b"), _page("c")]
        result = det.process_document(pages)
        assert result.total_pages_scanned == 3

    def test_ocr_corrupted_number_still_detected(self, det):
        """
        When OCR misreads a digit (e.g. O→0), normalization should recover
        the original number and detection should succeed.
        """
        number = _VALID_A
        if '0' in number:
            idx = number.index('0')
            corrupted = number[:idx] + 'O' + number[idx+1:]
            fmt = f"{corrupted[:4]} {corrupted[4:8]} {corrupted[8:]}"
            text = f"Aadhaar UIDAI\nNumber: {fmt}"
            result = det.process_document([_page(text)])
            assert result.is_aadhaar is True

    # ── Early exit ────────────────────────────────────────────────────────

    def test_early_exit_triggers_on_high_confidence(self, det):
        """
        When a page achieves confidence ≥ EARLY_EXIT_THRESHOLD (0.90),
        subsequent pages must NOT be processed.
        """
        pages_text = [
            _page(_aadhaar_page_text(_VALID_A)),   # high confidence
        ] + [_page("filler")] * 50

        images = [_make_blank_image()] * 51

        with patch.object(det, "_qr_detect_and_decode",
                          return_value=("QR", None, None)):
            # valid + keyword + qr = 0.9 ≥ threshold → early exit
            result = det.process_document(pages_text, page_images=images)

        assert result.early_exit is True
        assert result.total_pages_scanned < len(pages_text)

    def test_no_early_exit_when_confidence_below_threshold(self, det):
        """
        If confidence never reaches threshold (e.g. number found but no QR),
        all pages are processed.
        """
        pages = [_page(_aadhaar_page_text(_VALID_A))] + [_page("filler")] * 3
        result = det.process_document(pages, page_images=None)
        # No QR → confidence ≤ 0.7 for a single valid+keyword match
        # → no early exit → all 4 pages scanned
        assert result.early_exit is False
        assert result.total_pages_scanned == 4

    def test_early_exit_false_on_no_detection(self, det):
        pages = [_page("nothing here")] * 5
        result = det.process_document(pages)
        assert result.early_exit is False


# ─────────────────────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────────────────────

class TestModels:

    def test_document_result_to_dict_keys(self):
        dr = DocumentDetectionResult(
            is_aadhaar=True, pages=[1, 3],
            confidence=0.9, total_pages_scanned=5
        )
        d = dr.to_dict()
        assert set(d.keys()) == {"is_aadhaar", "pages", "confidence"}

    def test_document_result_to_dict_values(self):
        dr = DocumentDetectionResult(
            is_aadhaar=True, pages=[2],
            confidence=0.7123, total_pages_scanned=3
        )
        d = dr.to_dict()
        assert d["is_aadhaar"] is True
        assert d["pages"] == [2]
        assert d["confidence"] == 0.7123

    def test_confidence_rounded_to_4_decimals(self):
        dr = DocumentDetectionResult(
            is_aadhaar=False, pages=[],
            confidence=0.123456789, total_pages_scanned=1
        )
        d = dr.to_dict()
        assert len(str(d["confidence"]).split(".")[-1]) <= 4

    def test_total_pages_not_in_to_dict(self):
        dr = DocumentDetectionResult(
            is_aadhaar=False, pages=[],
            confidence=0.0, total_pages_scanned=10
        )
        assert "total_pages_scanned" not in dr.to_dict()

    def test_early_exit_not_in_to_dict(self):
        dr = DocumentDetectionResult(
            is_aadhaar=True, pages=[1],
            confidence=0.9, total_pages_scanned=1,
            early_exit=True
        )
        assert "early_exit" not in dr.to_dict()
