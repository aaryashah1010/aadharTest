"""
tests/test_integration_pipeline.py
────────────────────────────────────
Integration tests for IntegrationPipeline.

Strategy
────────
• All heavy dependencies (OCREngine, PDFProcessor, AadhaarDetector) are
  stubbed/mocked — tests run fast, fully offline, and without GPU/models.
• Real FileManager and _DetectedQueue are exercised (no mocks) to validate
  the resume, deduplication, and persistence logic.
• Temporary directories are used for all file I/O — no leftover state.

Run with:
    pytest tests/test_integration_pipeline.py -v
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# ── Helpers ───────────────────────────────────────────────────────────────────


def _make_pdf(path: Path) -> None:
    """Create a minimal valid PDF at *path* (single blank page)."""
    import fitz
    doc = fitz.open()
    doc.new_page()
    doc.save(str(path))
    doc.close()


def _make_corrupt_pdf(path: Path) -> None:
    """Write a file with a PDF header but corrupted body."""
    path.write_bytes(b"%PDF-1.4\ngarbage_content_not_valid")


def _blank_image() -> np.ndarray:
    return np.zeros((100, 100, 3), dtype=np.uint8)


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture()
def tmp_dirs(tmp_path):
    """Return (input_dir, output_dir, state_dir) as Path objects."""
    inp   = tmp_path / "input"
    out   = tmp_path / "output"
    state = tmp_path / "state"
    inp.mkdir()
    out.mkdir()
    state.mkdir()
    return inp, out, state


@pytest.fixture()
def pipeline_factory(tmp_dirs):
    """Factory that creates an IntegrationPipeline pointing at tmp dirs."""
    inp, out, state = tmp_dirs

    def _make(**kwargs):
        from src.pipeline.integration import IntegrationPipeline
        return IntegrationPipeline(
            input_folder  = str(inp),
            output_folder = str(out),
            model_dir     = "./models",  # not actually used (OCR mocked)
            state_dir     = str(state),
            **kwargs,
        )

    return _make, inp, out, state


# ── OCR / detector mocks ──────────────────────────────────────────────────────


def _mock_ocr_result(text: str = "", confidence: float = 0.5) -> dict:
    return {"text": text, "confidence": confidence}


def _mock_aadhaar_result(is_aadhaar: bool, confidence: float = 0.9, pages=None):
    """Return a DocumentDetectionResult-like object."""
    from src.modules.detector.models import DocumentDetectionResult
    return DocumentDetectionResult(
        is_aadhaar          = is_aadhaar,
        pages               = pages or ([1] if is_aadhaar else []),
        confidence          = confidence if is_aadhaar else 0.0,
        total_pages_scanned = 1,
        early_exit          = False,
    )


def _stub_process_document(is_aadhaar: bool):
    """Return a patched process_document that always returns a fixed result."""
    return lambda pages_text, page_images=None: _mock_aadhaar_result(is_aadhaar)


# ── _DetectedQueue unit tests ─────────────────────────────────────────────────


class TestDetectedQueue:

    def test_add_new_file(self, tmp_path):
        from src.pipeline.integration import _DetectedQueue
        q = _DetectedQueue(tmp_path / "q.json")
        assert q.add("/a/b.pdf") is True
        assert len(q) == 1

    def test_add_duplicate_ignored(self, tmp_path):
        from src.pipeline.integration import _DetectedQueue
        q = _DetectedQueue(tmp_path / "q.json")
        q.add("/a/b.pdf")
        assert q.add("/a/b.pdf") is False
        assert len(q) == 1

    def test_persisted_and_reloaded(self, tmp_path):
        from src.pipeline.integration import _DetectedQueue
        p = tmp_path / "q.json"
        # Use real tmp_path paths so Path.resolve() is deterministic on all OSes
        f1 = str(tmp_path / "file1.pdf")
        f2 = str(tmp_path / "file2.pdf")
        q1 = _DetectedQueue(p)
        q1.add(f1)
        q1.add(f2)

        q2 = _DetectedQueue(p)  # reload from disk
        assert len(q2) == 2
        assert str(Path(f1).resolve()) in q2.files
        assert str(Path(f2).resolve()) in q2.files

    def test_order_preserved(self, tmp_path):
        from src.pipeline.integration import _DetectedQueue
        q = _DetectedQueue(tmp_path / "q.json")
        paths = [str(tmp_path / f"file{i}.pdf") for i in range(5)]
        for p in paths:
            q.add(p)
        expected = [str(Path(p).resolve()) for p in paths]
        assert q.files == expected

    def test_corrupted_file_starts_fresh(self, tmp_path):
        from src.pipeline.integration import _DetectedQueue
        p = tmp_path / "q.json"
        p.write_text("NOT JSON {{{")
        q = _DetectedQueue(p)   # must not raise
        assert len(q) == 0


# ── IntegrationPipeline.run_detection_pass ────────────────────────────────────


class TestRunDetectionPass:

    def test_aadhaar_pdf_added_to_queue(self, pipeline_factory):
        make, inp, out, state = pipeline_factory
        pdf = inp / "scan.pdf"
        _make_pdf(pdf)

        pipeline = make()

        with (
            patch.object(
                pipeline, "_ensure_ocr",
                return_value=_mock_ocr("Aadhaar UIDAI"),
            ),
            patch(
                "src.pipeline.integration.AadhaarDetector.process_document",
                _stub_process_document(is_aadhaar=True),
            ),
        ):
            summary = _run_with_stubbed_ocr_and_pdf(pipeline, pdf, is_aadhaar=True)

        queue_path = state / "detected_queue.json"
        assert queue_path.exists()
        data = json.loads(queue_path.read_text())
        assert any(str(pdf.resolve()) in f for f in data["files"])

    def test_non_aadhaar_pdf_not_in_queue(self, pipeline_factory):
        make, inp, out, state = pipeline_factory
        pdf = inp / "invoice.pdf"
        _make_pdf(pdf)

        pipeline = make()
        _run_with_stubbed_ocr_and_pdf(pipeline, pdf, is_aadhaar=False)

        queue_path = state / "detected_queue.json"
        if queue_path.exists():
            data = json.loads(queue_path.read_text())
            assert not any(str(pdf.resolve()) in f for f in data.get("files", []))

    def test_corrupt_pdf_marked_error_pipeline_continues(self, pipeline_factory):
        make, inp, out, state = pipeline_factory
        good = inp / "good.pdf"
        bad  = inp / "bad.pdf"
        _make_pdf(good)
        _make_corrupt_pdf(bad)

        pipeline = make()
        summary = _run_with_stubbed_ocr_and_pdf(pipeline, good, is_aadhaar=True,
                                                  extra_corrupt=bad)

        # Pipeline must not have crashed; good file detected
        fm_state = json.loads((state / "file_manager_state.json").read_text())
        error_files = fm_state.get("error_files", {})
        assert any(str(bad.resolve()) in k for k in error_files)

    def test_resume_skips_already_processed_files(self, pipeline_factory):
        make, inp, out, state = pipeline_factory
        pdf1 = inp / "first.pdf"
        pdf2 = inp / "second.pdf"
        _make_pdf(pdf1)
        _make_pdf(pdf2)

        # First run — processes both
        pipeline1 = make()
        _run_with_stubbed_ocr_and_pdf(pipeline1, pdf1, is_aadhaar=False)

        # Read cursor after first run
        fm_state_before = json.loads((state / "file_manager_state.json").read_text())
        processed_before = fm_state_before.get("processed_files", [])

        # Second run — should resume and not re-process pdf1
        pipeline2 = make()
        _run_with_stubbed_ocr_and_pdf(pipeline2, pdf2, is_aadhaar=False)

        fm_state_after = json.loads((state / "file_manager_state.json").read_text())
        processed_after = fm_state_after.get("processed_files", [])

        # pdf1 should still be in processed (not double-counted)
        pdf1_count = sum(1 for p in processed_after if "first" in p)
        assert pdf1_count == 1, "first.pdf should appear exactly once in processed list"

    def test_empty_folder_returns_zero_summary(self, pipeline_factory):
        make, inp, out, state = pipeline_factory
        pipeline = make()
        summary = pipeline.run_detection_pass()
        assert summary["detected"] == 0


# ── launch_redaction_ui ───────────────────────────────────────────────────────


class TestLaunchRedactionUI:

    def test_launches_with_detected_files_only(self, pipeline_factory, tmp_path):
        make, inp, out, state = pipeline_factory
        pdf1 = inp / "a.pdf"
        pdf2 = inp / "b.pdf"
        _make_pdf(pdf1)
        _make_pdf(pdf2)

        # Manually populate queue with only pdf1
        from src.pipeline.integration import _DetectedQueue
        q = _DetectedQueue(state / "detected_queue.json")
        q.add(str(pdf1.resolve()))

        pipeline = make()
        mock_tool = MagicMock()

        # Qt and PDFRedactionTool are imported inside launch_redaction_ui(),
        # so patch at their source modules.
        with (
            patch("PyQt5.QtWidgets.QApplication"),
            patch("src.modules.redaction_tool.tool.PDFRedactionTool",
                  return_value=mock_tool) as tool_cls,
            patch("sys.exit"),
        ):
            pipeline.launch_redaction_ui()

        args, kwargs = tool_cls.call_args
        passed_files = kwargs.get("pdf_files") or (list(args)[0] if args else [])

        # Only pdf1 (which is in the queue) should be passed; pdf2 should not
        assert any("a.pdf" in f for f in passed_files)
        assert not any("b.pdf" in f for f in passed_files)

    def test_missing_queue_logs_warning(self, pipeline_factory, caplog):
        make, inp, out, state = pipeline_factory
        pipeline = make()

        import logging
        with caplog.at_level(logging.WARNING):
            pipeline.launch_redaction_ui()

        assert any("empty" in r.message.lower() or "missing" in r.message.lower()
                   for r in caplog.records)

    def test_nonexistent_files_filtered_from_queue(self, pipeline_factory):
        make, inp, out, state = pipeline_factory
        from src.pipeline.integration import _DetectedQueue
        q = _DetectedQueue(state / "detected_queue.json")
        # Add a path that does NOT exist on disk
        q._files.append("/ghost/nonexistent_xyz.pdf")
        q._seen.add("/ghost/nonexistent_xyz.pdf")
        q._save()

        pipeline = make()
        mock_tool = MagicMock()

        with (
            patch("PyQt5.QtWidgets.QApplication"),
            patch("src.modules.redaction_tool.tool.PDFRedactionTool",
                  return_value=mock_tool) as tool_cls,
            patch("sys.exit"),
        ):
            pipeline.launch_redaction_ui()

        # Tool should NOT have been called (zero valid files after filter)
        assert not tool_cls.called


# ── _process_one_file unit tests ──────────────────────────────────────────────


class TestProcessOneFile:
    """Test the static helper in isolation with fully stubbed dependencies."""

    def _make_mock_processor(self, processable: bool = True, pages=1):
        processor = MagicMock()
        load_result = MagicMock()
        load_result.is_processable = processable
        load_result.error_code = None
        processor.load_pdf.return_value = load_result

        if processable:
            images = [_blank_image() for _ in range(pages)]
            processor.extract_pages.return_value = iter(
                [{"page_number": i + 1, "image": img} for i, img in enumerate(images)]
            )
        return processor

    def _make_mock_ocr(self, text="Aadhaar UIDAI", confidence=0.9):
        engine = MagicMock()
        engine.run_multi_rotation.return_value = {"text": text, "confidence": confidence}
        return engine

    def test_aadhaar_file_returns_detected(self):
        from src.pipeline.integration import IntegrationPipeline
        processor = self._make_mock_processor(processable=True)
        ocr       = self._make_mock_ocr(text="Aadhaar UIDAI Government of India")
        detector  = MagicMock()
        detector.process_document.return_value = _mock_aadhaar_result(True)

        result = IntegrationPipeline._process_one_file(
            file_path = "/fake/doc.pdf",
            processor = processor,
            get_ocr   = lambda: ocr,
            detector  = detector,
        )
        assert result["status"] == "detected"
        assert result["confidence"] > 0

    def test_non_aadhaar_file_returns_not_aadhaar(self):
        from src.pipeline.integration import IntegrationPipeline
        processor = self._make_mock_processor(processable=True)
        ocr       = self._make_mock_ocr(text="Invoice No 1234", confidence=0.7)
        detector  = MagicMock()
        detector.process_document.return_value = _mock_aadhaar_result(False)

        result = IntegrationPipeline._process_one_file(
            file_path = "/fake/invoice.pdf",
            processor = processor,
            get_ocr   = lambda: ocr,
            detector  = detector,
        )
        assert result["status"] == "not_aadhaar"

    def test_unprocessable_pdf_returns_error(self):
        from src.pipeline.integration import IntegrationPipeline
        processor = self._make_mock_processor(processable=False)
        detector  = MagicMock()

        result = IntegrationPipeline._process_one_file(
            file_path = "/fake/corrupt.pdf",
            processor = processor,
            get_ocr   = lambda: MagicMock(),
            detector  = detector,
        )
        assert result["status"] == "error"
        assert "error_code" in result

    def test_ocr_engine_init_failure_returns_error(self):
        from src.pipeline.integration import IntegrationPipeline
        processor = self._make_mock_processor(processable=True)

        def bad_ocr():
            raise RuntimeError("Model not found")

        result = IntegrationPipeline._process_one_file(
            file_path = "/fake/doc.pdf",
            processor = processor,
            get_ocr   = bad_ocr,
            detector  = MagicMock(),
        )
        assert result["status"] == "error"
        assert result["error_code"] == "ERR_OCR_INIT"

    def test_detector_exception_returns_error(self):
        from src.pipeline.integration import IntegrationPipeline
        processor = self._make_mock_processor(processable=True)
        ocr       = self._make_mock_ocr()
        detector  = MagicMock()
        detector.process_document.side_effect = RuntimeError("boom")

        result = IntegrationPipeline._process_one_file(
            file_path = "/fake/doc.pdf",
            processor = processor,
            get_ocr   = lambda: ocr,
            detector  = detector,
        )
        assert result["status"] == "error"
        assert result["error_code"] == "ERR_DETECTOR"

    def test_multi_page_pdf_all_pages_sent_to_detector(self):
        from src.pipeline.integration import IntegrationPipeline
        processor = self._make_mock_processor(processable=True, pages=5)
        ocr       = self._make_mock_ocr()
        detector  = MagicMock()
        detector.process_document.return_value = _mock_aadhaar_result(False)

        IntegrationPipeline._process_one_file(
            file_path = "/fake/multi.pdf",
            processor = processor,
            get_ocr   = lambda: ocr,
            detector  = detector,
        )
        call_args = detector.process_document.call_args
        pages_text = call_args[1].get("pages_text") or call_args[0][0]
        assert len(pages_text) == 5


# ── Helpers used in integration tests ────────────────────────────────────────


def _mock_ocr(text: str):
    """Return a mock OCREngine whose run_multi_rotation always returns *text*."""
    engine = MagicMock()
    engine.run_multi_rotation.return_value = {"text": text, "confidence": 0.9}
    return engine


def _run_with_stubbed_ocr_and_pdf(
    pipeline,
    main_pdf: Path,
    is_aadhaar: bool,
    extra_corrupt: Path = None,
) -> dict:
    """
    Run pipeline.run_detection_pass() with:
      - PDFProcessor.extract_pages stubbed to yield one blank page from main_pdf
      - OCREngine.run_multi_rotation returning text appropriate for is_aadhaar
      - AadhaarDetector.process_document returning a fixed result
    """
    from src.pipeline.integration import IntegrationPipeline
    from src.modules.pdf_renderer.renderer import PDFProcessor
    from src.modules.detector.detector import AadhaarDetector

    blank = _blank_image()
    text  = "Aadhaar UIDAI Government of India 2345 6789 0123" if is_aadhaar else "Invoice"

    def fake_load_pdf(self_, path):
        lm = MagicMock()
        # Corrupt files should fail to load
        if extra_corrupt and str(Path(path).resolve()) == str(extra_corrupt.resolve()):
            lm.is_processable = False
            lm.error_code = MagicMock(value="ERR_PDF_CORRUPTED")
        else:
            lm.is_processable = True
            lm.error_code = None
        return lm

    def fake_extract_pages(self_):
        yield {"page_number": 1, "image": blank}

    def fake_process_document(self_, pages_text, page_images=None):
        return _mock_aadhaar_result(is_aadhaar)

    ocr_engine = MagicMock()
    ocr_engine.run_multi_rotation.return_value = {"text": text, "confidence": 0.9}

    with (
        patch.object(PDFProcessor, "load_pdf",    fake_load_pdf),
        patch.object(PDFProcessor, "extract_pages", fake_extract_pages),
        patch.object(AadhaarDetector, "process_document", fake_process_document),
        patch.object(
            IntegrationPipeline, "_ensure_ocr",
            staticmethod(lambda cached, model_dir: ocr_engine),
        ),
    ):
        return pipeline.run_detection_pass()
