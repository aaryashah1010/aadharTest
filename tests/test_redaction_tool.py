"""Smoke tests for the manual redaction UI module."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PyQt5")

from src.modules.redaction_tool.tool import PDFRedactionTool, build_pdf_file_list


def test_build_pdf_file_list_collects_only_pdf(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakePath:
        def __init__(self, value: str, is_file: bool = True) -> None:
            self._value = value
            self._is_file = is_file

        @property
        def suffix(self) -> str:
            return Path(self._value).suffix

        def is_file(self) -> bool:
            return self._is_file

        def __str__(self) -> str:
            return self._value

    fake_entries = [
        FakePath("C:/docs/z.pdf", True),
        FakePath("C:/docs/note.txt", True),
        FakePath("C:/docs/sub", False),
        FakePath("C:/docs/A.PDF", True),
        FakePath("C:/docs/a.pdf", True),
    ]

    monkeypatch.setattr(Path, "rglob", lambda self, pattern: fake_entries)

    files = build_pdf_file_list("C:/docs")

    assert files == ["C:/docs/A.PDF", "C:/docs/a.pdf", "C:/docs/z.pdf"]


def test_required_methods_exist() -> None:
    required = [
        "load_pdf",
        "render_page",
        "draw_mask",
        "delete_mask",
        "apply_redaction",
        "save_pdf",
        "next_pdf",
    ]
    for name in required:
        assert hasattr(PDFRedactionTool, name), f"Missing method: {name}"
