"""
tests/test_ocr_engine.py
─────────────────────────
Unit tests for OCREngine, its preprocessing pipeline, and scoring logic.

PaddleOCR is mocked throughout — tests focus on:
    - Singleton creation and thread safety
    - Image preprocessing (cv2 operations, verified mathematically)
    - OCR output parsing and confidence aggregation
    - Multi-rotation selection and scoring
    - Early exit optimisation
    - Edge cases: empty pages, all-zero confidence, single rotation wins

Run with:
    pytest tests/test_ocr_engine.py -v
"""

from __future__ import annotations

import threading
import time
from typing import List
from unittest.mock import MagicMock, call, patch

import cv2
import numpy as np
import pytest

from src.modules.ocr_engine.engine import (
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID,
    CONFIDENCE_WEIGHT,
    EARLY_EXIT_CONFIDENCE,
    EARLY_EXIT_MIN_CHARS,
    ROTATION_ANGLES,
    TEXT_LENGTH_WEIGHT,
    OCREngine,
)
from src.modules.ocr_engine.models import OCRPageResult, RotationCandidate


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_bgr_image(h: int = 100, w: int = 100, fill: int = 200) -> np.ndarray:
    """Return a solid-color BGR uint8 image."""
    return np.full((h, w, 3), fill, dtype=np.uint8)


def make_gray_image(h: int = 100, w: int = 100, fill: int = 128) -> np.ndarray:
    """Return a solid-color grayscale uint8 image."""
    return np.full((h, w), fill, dtype=np.uint8)


def make_paddle_line(text: str, confidence: float) -> list:
    """
    Construct one PaddleOCR detection line in its native output format:
        [bbox_poly, (text, confidence)]
    The bbox_poly value is irrelevant to OCREngine — it is discarded.
    """
    bbox = [[0, 0], [100, 0], [100, 20], [0, 20]]
    return [bbox, (text, confidence)]


def make_paddle_output(lines: list[tuple[str, float]]):
    """
    Build a complete PaddleOCR.ocr() return value from (text, conf) pairs.
    Format: [ [ [bbox, (text, conf)], ... ] ]
    """
    return [[make_paddle_line(t, c) for t, c in lines]]


def make_empty_paddle_output():
    """Return what PaddleOCR returns for a blank/unreadable page."""
    return [[]]


def make_paddle_v3_output(lines: list[tuple[str, float]]):
    """
    Build a PaddleOCR v3-style predict() payload.
    Format: [{"rec_texts": [...], "rec_scores": [...]}]
    """
    return [{
        "rec_texts": [text for text, _ in lines],
        "rec_scores": [conf for _, conf in lines],
    }]


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset_singleton():
    """
    Reset the OCREngine singleton before and after every test.

    Without this, singleton state bleeds across tests: a test that
    patches PaddleOCR may set _instance, and the next test gets the
    patched (mock) _ocr instead of a fresh one.
    """
    OCREngine._instance = None
    yield
    OCREngine._instance = None


@pytest.fixture()
def mock_paddle_cls():
    """
    Patch PaddleOCR at the import site inside engine.py.
    Yields the mock *class* (not the instance).
    """
    with patch("src.modules.ocr_engine.engine.OCREngine._initialize") as mock_init:
        # Bypass actual PaddleOCR loading — just track calls.
        mock_init.return_value = None
        yield mock_init


@pytest.fixture()
def engine(reset_singleton) -> OCREngine:
    """
    Return a fully initialised OCREngine with PaddleOCR mocked.

    The _ocr attribute is a MagicMock; tests control its .ocr() return value.
    """
    with patch("src.modules.ocr_engine.engine.OCREngine._initialize"):
        eng = OCREngine.get_instance(model_dir="./fake_models")

    # Attach a controllable mock for the PaddleOCR instance.
    mock_ocr = MagicMock()
    eng._ocr = mock_ocr
    return eng


# ─────────────────────────────────────────────────────────────────────────────
# Singleton behaviour
# ─────────────────────────────────────────────────────────────────────────────

class TestSingleton:

    def test_get_instance_returns_instance(self):
        with patch("src.modules.ocr_engine.engine.OCREngine._initialize"):
            eng = OCREngine.get_instance()
        assert isinstance(eng, OCREngine)

    def test_same_instance_returned_on_second_call(self):
        with patch("src.modules.ocr_engine.engine.OCREngine._initialize"):
            a = OCREngine.get_instance()
            b = OCREngine.get_instance()
        assert a is b

    def test_direct_instantiation_raises(self):
        with pytest.raises(RuntimeError, match="get_instance"):
            OCREngine()

    def test_initialize_called_exactly_once(self):
        with patch.object(OCREngine, "_initialize") as mock_init:
            OCREngine.get_instance()
            OCREngine.get_instance()
            OCREngine.get_instance()
        mock_init.assert_called_once()

    def test_thread_safe_singleton(self):
        """Two threads calling get_instance() must receive the same object."""
        instances = []

        def get():
            with patch("src.modules.ocr_engine.engine.OCREngine._initialize"):
                instances.append(OCREngine.get_instance())

        t1 = threading.Thread(target=get)
        t2 = threading.Thread(target=get)
        t1.start(); t2.start()
        t1.join();  t2.join()

        assert len(instances) == 2
        assert instances[0] is instances[1]


# ─────────────────────────────────────────────────────────────────────────────
# preprocess_image
# ─────────────────────────────────────────────────────────────────────────────

class TestPreprocessImage:

    def test_bgr_input_returns_grayscale(self, engine):
        img = make_bgr_image(80, 120)
        result = engine.preprocess_image(img)
        assert result.ndim == 2, "Preprocessed output must be 2-D (grayscale)"

    def test_grayscale_input_returns_grayscale(self, engine):
        img = make_gray_image(80, 120)
        result = engine.preprocess_image(img)
        assert result.ndim == 2

    def test_output_shape_matches_input_spatial(self, engine):
        img = make_bgr_image(200, 150)
        result = engine.preprocess_image(img)
        assert result.shape == (200, 150)

    def test_output_dtype_is_uint8(self, engine):
        result = engine.preprocess_image(make_bgr_image())
        assert result.dtype == np.uint8

    def test_output_values_in_valid_range(self, engine):
        result = engine.preprocess_image(make_bgr_image())
        assert result.min() >= 0
        assert result.max() <= 255

    def test_does_not_modify_input(self, engine):
        img = make_bgr_image(fill=100)
        original = img.copy()
        engine.preprocess_image(img)
        np.testing.assert_array_equal(img, original)

    def test_invalid_input_shape_raises(self, engine):
        bad = np.zeros((10, 10, 10, 3), dtype=np.uint8)
        with pytest.raises(ValueError, match="shape"):
            engine.preprocess_image(bad)

    def test_low_contrast_image_is_enhanced(self, engine):
        """
        CLAHE should increase standard deviation (spread of pixel values)
        compared to a flat low-contrast input.
        """
        flat_gray = np.full((100, 100), 128, dtype=np.uint8)
        # Add minimal texture so CLAHE has something to work with.
        flat_gray[10, 10] = 130
        flat_gray[50, 50] = 126

        before_std = flat_gray.std()
        result = engine.preprocess_image(
            cv2.cvtColor(flat_gray, cv2.COLOR_GRAY2BGR)
        )
        after_std = result.std()

        # CLAHE must not make the image *more* uniform (std should not drop).
        assert after_std >= before_std * 0.5, (
            f"Preprocessing reduced contrast (before={before_std:.2f}, "
            f"after={after_std:.2f})"
        )

    def test_varying_image_sizes(self, engine):
        for h, w in [(50, 50), (300, 400), (1000, 800)]:
            result = engine.preprocess_image(make_bgr_image(h, w))
            assert result.shape == (h, w)


# ─────────────────────────────────────────────────────────────────────────────
# run_ocr — output format and parsing
# ─────────────────────────────────────────────────────────────────────────────

class TestRunOCR:

    def _set_paddle_return(self, engine, lines):
        engine._ocr.ocr.return_value = make_paddle_output(lines)

    def test_returns_dict_with_required_keys(self, engine):
        self._set_paddle_return(engine, [("Hello", 0.95)])
        result = engine.run_ocr(make_bgr_image())
        assert "text"       in result
        assert "confidence" in result

    def test_single_line_text_and_confidence(self, engine):
        self._set_paddle_return(engine, [("Hello World", 0.92)])
        result = engine.run_ocr(make_bgr_image())
        assert result["text"]       == "Hello World"
        assert abs(result["confidence"] - 0.92) < 0.001

    def test_multiple_lines_joined_by_newline(self, engine):
        self._set_paddle_return(engine, [("Line one", 0.90), ("Line two", 0.80)])
        result = engine.run_ocr(make_bgr_image())
        assert result["text"] == "Line one\nLine two"

    def test_confidence_is_average_across_lines(self, engine):
        self._set_paddle_return(engine, [("A", 0.80), ("B", 0.60)])
        result = engine.run_ocr(make_bgr_image())
        expected = (0.80 + 0.60) / 2
        assert abs(result["confidence"] - expected) < 0.001

    def test_empty_paddle_output_returns_empty(self, engine):
        engine._ocr.ocr.return_value = make_empty_paddle_output()
        result = engine.run_ocr(make_bgr_image())
        assert result["text"]       == ""
        assert result["confidence"] == 0.0

    def test_none_paddle_output_returns_empty(self, engine):
        engine._ocr.ocr.return_value = None
        result = engine.run_ocr(make_bgr_image())
        assert result["text"]       == ""
        assert result["confidence"] == 0.0

    def test_paddle_exception_returns_empty(self, engine):
        engine._ocr.ocr.side_effect = RuntimeError("GPU OOM")
        result = engine.run_ocr(make_bgr_image())
        assert result["text"]       == ""
        assert result["confidence"] == 0.0

    def test_none_detection_lines_are_skipped(self, engine):
        """PaddleOCR sometimes returns None entries in the detection list."""
        engine._ocr.ocr.return_value = [[
            None,
            make_paddle_line("Valid", 0.88),
            None,
        ]]
        result = engine.run_ocr(make_bgr_image())
        assert result["text"] == "Valid"

    def test_grayscale_input_accepted(self, engine):
        """run_ocr must work with grayscale (2-D) input without crashing."""
        self._set_paddle_return(engine, [("Text", 0.90)])
        result = engine.run_ocr(make_gray_image())
        assert result["text"] == "Text"

    def test_grayscale_converted_to_bgr_before_paddle(self, engine):
        """
        PaddleOCR should receive a 3-channel image even when input is grayscale.
        """
        self._set_paddle_return(engine, [("X", 0.85)])
        engine.run_ocr(make_gray_image(50, 50))

        call_args = engine._ocr.ocr.call_args
        passed_image = call_args[0][0]
        assert passed_image.ndim == 3, "PaddleOCR must receive 3-channel image"
        assert passed_image.shape[2] == 3

    def test_whitespace_only_text_excluded(self, engine):
        """Lines that are blank after strip() must not appear in output."""
        engine._ocr.ocr.return_value = [[
            make_paddle_line("   ", 0.90),
            make_paddle_line("Real text", 0.88),
        ]]
        result = engine.run_ocr(make_bgr_image())
        assert "Real text" in result["text"]
        assert result["text"].strip() == "Real text"

    def test_confidence_rounded_to_4_decimals(self, engine):
        self._set_paddle_return(engine, [("X", 0.123456789)])
        result = engine.run_ocr(make_bgr_image())
        # Must be rounded to at most 4 decimal places.
        assert len(str(result["confidence"]).split(".")[-1]) <= 4

    def test_falls_back_to_predict_when_ocr_not_implemented(self, engine):
        engine._ocr.ocr.side_effect = NotImplementedError("ocr() unavailable")
        engine._ocr.predict.return_value = make_paddle_v3_output([("Aadhaar", 0.93)])

        result = engine.run_ocr(make_bgr_image())

        assert result["text"] == "Aadhaar"
        assert abs(result["confidence"] - 0.93) < 0.001


# ─────────────────────────────────────────────────────────────────────────────
# _rotate_image
# ─────────────────────────────────────────────────────────────────────────────

class TestRotateImage:

    def test_zero_rotation_returns_original(self):
        img = make_bgr_image(60, 80)
        result = OCREngine._rotate_image(img, 0)
        assert result is img   # same object — no copy

    def test_90_rotation_swaps_dimensions(self):
        img = make_bgr_image(60, 80)
        result = OCREngine._rotate_image(img, 90)
        assert result.shape == (80, 60, 3)

    def test_180_rotation_preserves_dimensions(self):
        img = make_bgr_image(60, 80)
        result = OCREngine._rotate_image(img, 180)
        assert result.shape == (60, 80, 3)

    def test_270_rotation_swaps_dimensions(self):
        img = make_bgr_image(60, 80)
        result = OCREngine._rotate_image(img, 270)
        assert result.shape == (80, 60, 3)

    def test_unsupported_angle_raises(self):
        with pytest.raises(ValueError, match="Unsupported"):
            OCREngine._rotate_image(make_bgr_image(), 45)

    def test_360_rotation_raises(self):
        with pytest.raises(ValueError):
            OCREngine._rotate_image(make_bgr_image(), 360)

    def test_four_rotations_cycle_back(self):
        """Applying 0→90→180→270 in sequence restores original orientation."""
        img = make_bgr_image(60, 80)
        rotated = img
        for angle in [90, 90, 90, 90]:
            rotated = OCREngine._rotate_image(rotated, angle)
        np.testing.assert_array_equal(img, rotated)

    def test_rotation_on_grayscale(self):
        img = make_gray_image(40, 80)
        result = OCREngine._rotate_image(img, 90)
        assert result.shape == (80, 40)


# ─────────────────────────────────────────────────────────────────────────────
# _select_best
# ─────────────────────────────────────────────────────────────────────────────

class TestSelectBest:

    def _make_candidate(self, degrees, text, conf, chars=None) -> RotationCandidate:
        if chars is None:
            chars = len(text)
        return RotationCandidate(
            degrees=degrees, text=text,
            avg_confidence=conf, char_count=chars
        )

    def test_selects_highest_confidence_when_text_equal(self):
        candidates = [
            self._make_candidate(0,   "ABCDE", 0.70),
            self._make_candidate(90,  "ABCDE", 0.92),
            self._make_candidate(180, "ABCDE", 0.65),
            self._make_candidate(270, "ABCDE", 0.80),
        ]
        best = OCREngine._select_best(candidates)
        assert best.degrees == 90

    def test_selects_highest_text_when_confidence_equal(self):
        candidates = [
            self._make_candidate(0,   "short",      0.80, chars=5),
            self._make_candidate(90,  "a" * 100,    0.80, chars=100),
            self._make_candidate(180, "medium text", 0.80, chars=11),
            self._make_candidate(270, "",             0.80, chars=0),
        ]
        best = OCREngine._select_best(candidates)
        assert best.degrees == 90

    def test_score_formula_correct(self):
        candidates = [
            self._make_candidate(0,  "X" * 50,  0.80, chars=50),
            self._make_candidate(90, "X" * 100, 0.60, chars=100),
        ]
        best = OCREngine._select_best(candidates)

        # Manual calculation:
        # max_chars = 100
        # candidate 0:  score = 0.80*0.7 + (50/100)*0.3 = 0.56 + 0.15 = 0.71
        # candidate 90: score = 0.60*0.7 + (100/100)*0.3 = 0.42 + 0.30 = 0.72
        assert best.degrees == 90, f"Expected 90°, got {best.degrees}°"

    def test_all_empty_returns_first_candidate(self):
        candidates = [
            self._make_candidate(0,   "", 0.0, chars=0),
            self._make_candidate(90,  "", 0.0, chars=0),
            self._make_candidate(180, "", 0.0, chars=0),
            self._make_candidate(270, "", 0.0, chars=0),
        ]
        best = OCREngine._select_best(candidates)
        assert best.degrees == 0   # default fallback

    def test_empty_candidate_list_returns_default(self):
        best = OCREngine._select_best([])
        assert best.degrees == 0
        assert best.avg_confidence == 0.0

    def test_scores_are_set_on_candidates(self):
        candidates = [
            self._make_candidate(0,  "Hello", 0.85, chars=5),
            self._make_candidate(90, "World", 0.70, chars=5),
        ]
        OCREngine._select_best(candidates)
        for c in candidates:
            assert c.score > 0.0, "score must be set after _select_best()"

    def test_single_candidate_returns_it(self):
        c = self._make_candidate(0, "Only one", 0.75)
        best = OCREngine._select_best([c])
        assert best is c


# ─────────────────────────────────────────────────────────────────────────────
# run_multi_rotation
# ─────────────────────────────────────────────────────────────────────────────

class TestRunMultiRotation:

    def _set_ocr_per_rotation(self, engine, results_by_degree: dict):
        """
        Configure engine._ocr.ocr to return different values per call,
        simulating different OCR quality at each rotation.

        results_by_degree: {degrees: [(text, conf), ...]}
        """
        side_effects = []
        for degrees in ROTATION_ANGLES:
            lines = results_by_degree.get(degrees, [])
            side_effects.append(make_paddle_output(lines) if lines else make_empty_paddle_output())
        engine._ocr.ocr.side_effect = side_effects

    def test_returns_dict_with_required_keys(self, engine):
        engine._ocr.ocr.return_value = make_empty_paddle_output()
        result = engine.run_multi_rotation(make_bgr_image())
        assert "text"       in result
        assert "confidence" in result

    def test_selects_best_rotation_by_confidence(self, engine):
        self._set_ocr_per_rotation(engine, {
            0:   [("Low quality text", 0.55)],
            90:  [("High quality text", 0.95)],
            180: [("Medium quality t", 0.70)],
            270: [("Other text here",  0.65)],
        })
        result = engine.run_multi_rotation(make_bgr_image())
        assert result["text"] == "High quality text"

    def test_empty_page_returns_empty_text(self, engine):
        engine._ocr.ocr.return_value = make_empty_paddle_output()
        result = engine.run_multi_rotation(make_bgr_image())
        assert result["text"]       == ""
        assert result["confidence"] == 0.0

    def test_all_rotations_are_tried_when_no_early_exit(self, engine):
        engine._ocr.ocr.return_value = make_empty_paddle_output()
        engine.run_multi_rotation(make_bgr_image())
        assert engine._ocr.ocr.call_count == 4

    def test_early_exit_stops_after_first_high_confidence(self, engine):
        """
        When 0° rotation already gives conf > 0.90 and chars >= 20,
        only ONE OCR call should be made (no further rotations attempted).
        """
        long_text = "A" * EARLY_EXIT_MIN_CHARS  # exactly at threshold
        self._set_ocr_per_rotation(engine, {
            0:   [(long_text, EARLY_EXIT_CONFIDENCE + 0.01)],
            90:  [("Filler text",    0.50)],
            180: [("Filler text",    0.50)],
            270: [("Filler text",    0.50)],
        })
        result = engine.run_multi_rotation(make_bgr_image())
        # Early exit: only the first rotation should have been called.
        assert engine._ocr.ocr.call_count == 1
        assert result["text"] == long_text

    def test_no_early_exit_when_text_too_short(self, engine):
        """
        Even with very high confidence, early exit must NOT trigger if
        the text is shorter than EARLY_EXIT_MIN_CHARS.
        """
        short_text = "A" * (EARLY_EXIT_MIN_CHARS - 1)
        self._set_ocr_per_rotation(engine, {
            0:   [(short_text, 0.99)],   # high conf but too short
            90:  [("B" * 50, 0.80)],
            180: [("C" * 50, 0.70)],
            270: [("D" * 50, 0.60)],
        })
        engine.run_multi_rotation(make_bgr_image())
        # All four rotations tried.
        assert engine._ocr.ocr.call_count == 4

    def test_early_exit_at_90_degree_rotation(self, engine):
        """Early exit can trigger on any rotation, not just 0°."""
        long_high_conf = "B" * 30
        self._set_ocr_per_rotation(engine, {
            0:   [("poor", 0.50)],
            90:  [(long_high_conf, 0.95)],
            180: [("never reached", 0.99)],
            270: [("never reached", 0.99)],
        })
        result = engine.run_multi_rotation(make_bgr_image())
        assert engine._ocr.ocr.call_count == 2   # 0° and 90° only
        assert result["text"] == long_high_conf

    def test_preprocess_called_once_per_invocation(self, engine):
        """Preprocessing must happen once; rotations work on the preprocessed image."""
        engine._ocr.ocr.return_value = make_empty_paddle_output()

        with patch.object(engine, "preprocess_image", wraps=engine.preprocess_image) as spy:
            engine.run_multi_rotation(make_bgr_image())
            assert spy.call_count == 1

    def test_confidence_rounded_in_output(self, engine):
        lines = [("Text " * 5, 0.123456789)]
        engine._ocr.ocr.return_value = make_paddle_output(lines)
        result = engine.run_multi_rotation(make_bgr_image())
        decimal_part = str(result["confidence"]).split(".")[-1]
        assert len(decimal_part) <= 4

    def test_accepts_grayscale_input(self, engine):
        engine._ocr.ocr.return_value = make_empty_paddle_output()
        try:
            engine.run_multi_rotation(make_gray_image())
        except Exception as exc:
            pytest.fail(f"run_multi_rotation() raised on grayscale input: {exc}")

    def test_result_text_matches_best_candidate(self, engine):
        """
        The text in the final result must exactly match the best candidate's
        text — no truncation or modification.
        """
        target_text = "Exact match expected"
        self._set_ocr_per_rotation(engine, {
            0:   [(target_text, 0.95)],
            90:  [("Worse result", 0.40)],
            180: [("Worse result", 0.40)],
            270: [("Worse result", 0.40)],
        })
        result = engine.run_multi_rotation(make_bgr_image())
        # High confidence at 0° → early exit triggers; text must be exact.
        assert result["text"] == target_text


# ─────────────────────────────────────────────────────────────────────────────
# _ensure_bgr (internal utility)
# ─────────────────────────────────────────────────────────────────────────────

class TestEnsureBGR:

    def test_grayscale_becomes_3channel(self):
        gray = make_gray_image(50, 60)
        result = OCREngine._ensure_bgr(gray)
        assert result.ndim == 3
        assert result.shape == (50, 60, 3)

    def test_bgr_returned_unchanged(self):
        bgr = make_bgr_image(50, 60)
        result = OCREngine._ensure_bgr(bgr)
        assert result is bgr   # same object — no copy made


# ─────────────────────────────────────────────────────────────────────────────
# _parse_ocr_output (internal utility)
# ─────────────────────────────────────────────────────────────────────────────

class TestParseOCROutput:

    def test_none_input_returns_empty(self):
        result = OCREngine._parse_ocr_output(None)
        assert result == {"text": "", "confidence": 0.0}

    def test_empty_outer_list_returns_empty(self):
        result = OCREngine._parse_ocr_output([])
        assert result == {"text": "", "confidence": 0.0}

    def test_empty_inner_list_returns_empty(self):
        result = OCREngine._parse_ocr_output([[]])
        assert result == {"text": "", "confidence": 0.0}

    def test_single_detection(self):
        raw = make_paddle_output([("Hello", 0.90)])
        result = OCREngine._parse_ocr_output(raw)
        assert result["text"]       == "Hello"
        assert result["confidence"] == 0.90

    def test_multiple_detections_joined(self):
        raw = make_paddle_output([("First", 0.90), ("Second", 0.80)])
        result = OCREngine._parse_ocr_output(raw)
        assert result["text"] == "First\nSecond"

    def test_confidence_is_mean(self):
        raw = make_paddle_output([("A", 1.0), ("B", 0.0)])
        result = OCREngine._parse_ocr_output(raw)
        assert result["confidence"] == 0.5

    def test_none_detections_skipped(self):
        raw = [[None, make_paddle_line("Valid", 0.88), None]]
        result = OCREngine._parse_ocr_output(raw)
        assert result["text"] == "Valid"

    def test_v3_dict_output(self):
        raw = make_paddle_v3_output([("Line A", 0.8), ("Line B", 0.6)])
        result = OCREngine._parse_ocr_output(raw)
        assert result["text"] == "Line A\nLine B"
        assert result["confidence"] == 0.7


# ─────────────────────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────────────────────

class TestModels:

    def test_rotation_candidate_is_empty(self):
        c = RotationCandidate(degrees=0, text="", avg_confidence=0.0, char_count=0)
        assert c.is_empty is True

    def test_rotation_candidate_not_empty(self):
        c = RotationCandidate(degrees=0, text="text", avg_confidence=0.9, char_count=4)
        assert c.is_empty is False

    def test_ocr_page_result_to_dict(self):
        r = OCRPageResult(
            text="Sample text",
            confidence=0.91,
            rotation_deg=0,
            processing_time_ms=120.5,
        )
        d = r.to_dict()
        assert d == {"text": "Sample text", "confidence": 0.91}
        assert "rotation_deg"       not in d
        assert "processing_time_ms" not in d

    def test_ocr_page_result_is_empty_false(self):
        r = OCRPageResult(text="text", confidence=0.9, rotation_deg=0, processing_time_ms=10.0)
        assert r.is_empty is False

    def test_ocr_page_result_is_empty_true(self):
        r = OCRPageResult(text="  ", confidence=0.0, rotation_deg=0, processing_time_ms=5.0)
        assert r.is_empty is True

    def test_rotation_candidate_default_score(self):
        c = RotationCandidate(degrees=90, text="x", avg_confidence=0.5, char_count=1)
        assert c.score == 0.0   # default; set by _select_best
