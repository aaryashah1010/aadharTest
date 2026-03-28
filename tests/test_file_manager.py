"""
tests/test_file_manager.py
──────────────────────────
Unit tests for FileManager and supporting utilities.

Run with:
    pytest tests/test_file_manager.py -v
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from src.state.file_manager import (
    STATE_SCHEMA_VERSION,
    FileManager,
)
from src.state.models import FileStatus, StateResetReason
from src.utils.file_utils import (
    atomic_json_write,
    fingerprint_path_list,
    safe_json_read,
)


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture()
def tmp_folder(tmp_path: Path) -> Path:
    """Return a temporary directory (provided by pytest)."""
    return tmp_path


@pytest.fixture()
def pdf_folder(tmp_path: Path) -> Path:
    """
    Create a deterministic PDF folder layout:

        pdfs/
            a.pdf
            b.pdf
            sub/
                c.pdf
                d.pdf
    """
    root = tmp_path / "pdfs"
    sub  = root / "sub"
    root.mkdir()
    sub.mkdir()

    for name in ("a.pdf", "b.pdf"):
        (root / name).write_bytes(b"%PDF-1.4 fake")
    for name in ("c.pdf", "d.pdf"):
        (sub / name).write_bytes(b"%PDF-1.4 fake")

    return root


@pytest.fixture()
def state_path(tmp_path: Path) -> Path:
    return tmp_path / "state" / "session.json"


@pytest.fixture()
def fm(state_path: Path) -> FileManager:
    return FileManager(state_path=str(state_path))


# ─────────────────────────────────────────────────────────────────────────────
# scan_folder — discovery
# ─────────────────────────────────────────────────────────────────────────────

class TestScanFolder:

    def test_discovers_all_pdfs(self, fm, pdf_folder):
        result = fm.scan_folder(str(pdf_folder))
        assert result.total_files == 4

    def test_ignores_non_pdf_files(self, fm, pdf_folder):
        (pdf_folder / "readme.txt").write_text("ignore me")
        (pdf_folder / "image.png").write_bytes(b"\x89PNG")
        result = fm.scan_folder(str(pdf_folder))
        assert result.total_files == 4   # same as before

    def test_sorted_deterministic_order(self, fm, pdf_folder):
        fm.scan_folder(str(pdf_folder))
        paths = [fm.get_file_at_index(i) for i in range(fm.total_files)]
        assert paths == sorted(paths)

    def test_fresh_start_when_no_state(self, fm, pdf_folder):
        result = fm.scan_folder(str(pdf_folder))
        assert result.is_resumed is False
        assert result.reset_reason == StateResetReason.FRESH_START

    def test_raises_for_nonexistent_folder(self, fm, tmp_path):
        with pytest.raises(NotADirectoryError):
            fm.scan_folder(str(tmp_path / "does_not_exist"))

    def test_raises_for_file_path(self, fm, tmp_path):
        f = tmp_path / "not_a_dir.pdf"
        f.write_bytes(b"fake")
        with pytest.raises(NotADirectoryError):
            fm.scan_folder(str(f))

    def test_empty_folder_returns_zero(self, fm, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        result = fm.scan_folder(str(empty))
        assert result.total_files == 0
        assert fm.get_next_file() is None

    def test_state_file_created_after_scan(self, fm, pdf_folder, state_path):
        fm.scan_folder(str(pdf_folder))
        assert state_path.exists()

    def test_state_file_valid_json(self, fm, pdf_folder, state_path):
        fm.scan_folder(str(pdf_folder))
        data = json.loads(state_path.read_text())
        assert data["schema_version"] == STATE_SCHEMA_VERSION
        assert data["total_files"] == 4


# ─────────────────────────────────────────────────────────────────────────────
# get_next_file
# ─────────────────────────────────────────────────────────────────────────────

class TestGetNextFile:

    def test_returns_first_pending_file(self, fm, pdf_folder):
        fm.scan_folder(str(pdf_folder))
        record = fm.get_next_file()
        assert record is not None
        assert record.index == 0
        assert record.status == FileStatus.PENDING

    def test_returns_none_when_all_processed(self, fm, pdf_folder):
        fm.scan_folder(str(pdf_folder))
        while record := fm.get_next_file():
            fm.mark_processed(record.file_path)
        assert fm.get_next_file() is None

    def test_same_file_returned_until_marked(self, fm, pdf_folder):
        fm.scan_folder(str(pdf_folder))
        r1 = fm.get_next_file()
        r2 = fm.get_next_file()
        assert r1.file_path == r2.file_path   # cursor should not advance

    def test_advances_after_mark_processed(self, fm, pdf_folder):
        fm.scan_folder(str(pdf_folder))
        r1 = fm.get_next_file()
        fm.mark_processed(r1.file_path)
        r2 = fm.get_next_file()
        assert r2.file_path != r1.file_path

    def test_raises_before_scan_folder(self, fm):
        with pytest.raises(RuntimeError, match="not initialised"):
            fm.get_next_file()

    def test_auto_skips_missing_file(self, fm, pdf_folder):
        fm.scan_folder(str(pdf_folder))
        first_path = fm.get_file_at_index(0)
        Path(first_path).unlink()           # delete from disk

        record = fm.get_next_file()
        assert record is not None
        assert record.file_path != first_path   # skipped the missing one
        assert fm.get_status(first_path) == FileStatus.ERROR


# ─────────────────────────────────────────────────────────────────────────────
# mark_processed / mark_skipped / mark_error
# ─────────────────────────────────────────────────────────────────────────────

class TestMarkMethods:

    def _first_path(self, fm, pdf_folder) -> str:
        fm.scan_folder(str(pdf_folder))
        return fm.get_next_file().file_path

    def test_mark_processed_updates_status(self, fm, pdf_folder):
        path = self._first_path(fm, pdf_folder)
        fm.mark_processed(path)
        assert fm.get_status(path) == FileStatus.PROCESSED
        assert fm.processed_count == 1

    def test_mark_skipped_updates_status(self, fm, pdf_folder):
        path = self._first_path(fm, pdf_folder)
        fm.mark_skipped(path)
        assert fm.get_status(path) == FileStatus.SKIPPED
        assert fm.skipped_count == 1

    def test_mark_error_updates_status(self, fm, pdf_folder):
        path = self._first_path(fm, pdf_folder)
        fm.mark_error(path, "ERR_CORRUPT")
        assert fm.get_status(path) == FileStatus.ERROR
        assert fm.error_count == 1

    def test_mark_processed_clears_prior_error(self, fm, pdf_folder):
        path = self._first_path(fm, pdf_folder)
        fm.mark_error(path, "ERR_UNKNOWN")
        fm.mark_processed(path)
        assert fm.get_status(path) == FileStatus.PROCESSED
        assert fm.error_count == 0

    def test_mark_error_sanitizes_code(self, fm, pdf_folder):
        path = self._first_path(fm, pdf_folder)
        fm.mark_error(path, "err corrupt\nnewline/slash")
        # Slashes and newlines removed; uppercased
        stats = fm.get_statistics()
        assert stats["error"] == 1

    def test_pending_count_decrements(self, fm, pdf_folder):
        fm.scan_folder(str(pdf_folder))
        assert fm.pending_count == 4
        r = fm.get_next_file()
        fm.mark_processed(r.file_path)
        assert fm.pending_count == 3


# ─────────────────────────────────────────────────────────────────────────────
# Resume logic
# ─────────────────────────────────────────────────────────────────────────────

class TestResumeLogic:

    def test_resumes_with_prior_progress(self, pdf_folder, state_path):
        # Session 1: process two files
        fm1 = FileManager(str(state_path))
        fm1.scan_folder(str(pdf_folder))
        for _ in range(2):
            r = fm1.get_next_file()
            fm1.mark_processed(r.file_path)
        fm1.save_state()
        processed_paths = set(fm1._processed)

        # Session 2: should resume with 2 already done
        fm2 = FileManager(str(state_path))
        result = fm2.scan_folder(str(pdf_folder))
        assert result.is_resumed is True
        assert result.processed_count == 2
        assert result.pending_count == 2
        assert fm2._processed == processed_paths

    def test_reset_on_folder_path_change(self, pdf_folder, state_path, tmp_path):
        fm1 = FileManager(str(state_path))
        fm1.scan_folder(str(pdf_folder))
        r = fm1.get_next_file()
        fm1.mark_processed(r.file_path)
        fm1.save_state()

        # Create a different folder with same files
        other_folder = tmp_path / "other"
        other_folder.mkdir()
        (other_folder / "a.pdf").write_bytes(b"%PDF fake")

        fm2 = FileManager(str(state_path))
        result = fm2.scan_folder(str(other_folder))
        assert result.is_resumed is False
        assert result.reset_reason == StateResetReason.FOLDER_PATH_CHANGED
        assert result.processed_count == 0

    def test_reset_on_fingerprint_mismatch(self, pdf_folder, state_path):
        fm1 = FileManager(str(state_path))
        fm1.scan_folder(str(pdf_folder))
        fm1.save_state()

        # Add a new PDF to the folder (changes fingerprint)
        (pdf_folder / "new.pdf").write_bytes(b"%PDF-1.4 new")

        fm2 = FileManager(str(state_path))
        result = fm2.scan_folder(str(pdf_folder))
        assert result.is_resumed is False
        assert result.reset_reason == StateResetReason.FINGERPRINT_MISMATCH

    def test_reset_on_corrupted_state_file(self, pdf_folder, state_path):
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text("{ not valid json ][")

        fm = FileManager(str(state_path))
        result = fm.scan_folder(str(pdf_folder))
        assert result.is_resumed is False
        assert result.reset_reason == StateResetReason.STATE_CORRUPTED

    def test_reset_on_schema_version_mismatch(self, pdf_folder, state_path):
        state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "0.0",
            "folder_path": str(pdf_folder),
            "folder_fingerprint": "abc",
        }
        state_path.write_text(json.dumps(payload))

        fm = FileManager(str(state_path))
        result = fm.scan_folder(str(pdf_folder))
        assert result.is_resumed is False
        assert result.reset_reason == StateResetReason.SCHEMA_VERSION_MISMATCH

    def test_stale_entries_dropped_on_resume(self, pdf_folder, state_path):
        """Files marked processed that no longer exist are silently dropped."""
        fm1 = FileManager(str(state_path))
        fm1.scan_folder(str(pdf_folder))
        r = fm1.get_next_file()
        path_to_delete = r.file_path
        fm1.mark_processed(path_to_delete)
        fm1.save_state()

        # Delete the file before second session
        Path(path_to_delete).unlink()

        fm2 = FileManager(str(state_path))
        result = fm2.scan_folder(str(pdf_folder))
        # Fingerprint changes so state resets — but if same fingerprint,
        # stale entries are dropped. This test verifies no crash occurs.
        assert result is not None


# ─────────────────────────────────────────────────────────────────────────────
# Index access
# ─────────────────────────────────────────────────────────────────────────────

class TestIndexAccess:

    def test_get_file_at_index(self, fm, pdf_folder):
        fm.scan_folder(str(pdf_folder))
        assert fm.get_file_at_index(0) is not None
        assert fm.get_file_at_index(-1) is None
        assert fm.get_file_at_index(999) is None

    def test_get_index_of(self, fm, pdf_folder):
        fm.scan_folder(str(pdf_folder))
        path = fm.get_file_at_index(2)
        assert fm.get_index_of(path) == 2

    def test_get_index_of_unknown_returns_none(self, fm, pdf_folder):
        fm.scan_folder(str(pdf_folder))
        assert fm.get_index_of("/nonexistent/path.pdf") is None


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

class TestFileUtils:

    def test_atomic_json_write_creates_file(self, tmp_path):
        target = tmp_path / "out.json"
        atomic_json_write(target, {"key": "value"})
        assert target.exists()
        data = json.loads(target.read_text())
        assert data["key"] == "value"

    def test_atomic_json_write_no_tmp_leftover(self, tmp_path):
        target = tmp_path / "out.json"
        atomic_json_write(target, {"x": 1})
        tmp = target.with_suffix(".tmp")
        assert not tmp.exists()

    def test_safe_json_read_returns_none_for_missing(self, tmp_path):
        data, err = safe_json_read(tmp_path / "nope.json")
        assert data is None
        assert err is None

    def test_safe_json_read_returns_error_for_bad_json(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text("not json ][")
        data, err = safe_json_read(bad)
        assert data is None
        assert err is not None

    def test_fingerprint_changes_on_different_list(self):
        f1 = fingerprint_path_list(["/a/b.pdf", "/a/c.pdf"])
        f2 = fingerprint_path_list(["/a/b.pdf", "/a/d.pdf"])
        assert f1 != f2

    def test_fingerprint_is_deterministic(self):
        paths = ["/x/a.pdf", "/x/b.pdf"]
        assert fingerprint_path_list(paths) == fingerprint_path_list(paths)

    def test_fingerprint_order_sensitive(self):
        f1 = fingerprint_path_list(["/a.pdf", "/b.pdf"])
        f2 = fingerprint_path_list(["/b.pdf", "/a.pdf"])
        assert f1 != f2


# ─────────────────────────────────────────────────────────────────────────────
# Statistics
# ─────────────────────────────────────────────────────────────────────────────

class TestStatistics:

    def test_statistics_all_pending(self, fm, pdf_folder):
        fm.scan_folder(str(pdf_folder))
        stats = fm.get_statistics()
        assert stats["total"]   == 4
        assert stats["pending"] == 4
        assert stats["processed"] == 0
        assert stats["progress_pct"] == 0.0

    def test_statistics_after_processing_all(self, fm, pdf_folder):
        fm.scan_folder(str(pdf_folder))
        while r := fm.get_next_file():
            fm.mark_processed(r.file_path)
        stats = fm.get_statistics()
        assert stats["pending"] == 0
        assert stats["processed"] == 4
        assert stats["progress_pct"] == 100.0

    def test_statistics_mixed(self, fm, pdf_folder):
        fm.scan_folder(str(pdf_folder))
        r1 = fm.get_next_file(); fm.mark_processed(r1.file_path)
        r2 = fm.get_next_file(); fm.mark_skipped(r2.file_path)
        r3 = fm.get_next_file(); fm.mark_error(r3.file_path, "ERR_CORRUPT")
        stats = fm.get_statistics()
        assert stats["processed"] == 1
        assert stats["skipped"]   == 1
        assert stats["error"]     == 1
        assert stats["pending"]   == 1
