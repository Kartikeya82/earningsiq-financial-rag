"""Tests for src/extraction/extractor.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from src.extraction.extractor import (
    _build_section_blocks,
    _convert_tables,
    extract_text,
    validate_extraction,
)

# ---------------------------------------------------------------------------
# Shared fixtures and helpers
# ---------------------------------------------------------------------------

SAMPLE_MANIFEST: dict[str, str] = {
    "ticker": "AAPL",
    "cik": "0000320193",
    "company_name": "Apple Inc.",
    "form_type": "10-K",
    "fiscal_year": "FY2023",
    "accession_number": "0000320193-23-000106",
    "primary_document": "primary.html",
    "document_extension": ".html",
    "downloaded_at": "2026-01-01T00:00:00+00:00",
    "source": "sec-edgar-downloader",
}

# Minimal HTML with cover content, two TOC stubs, two body sections, and one table.
# The \xa0 non-breaking spaces between the item number and title replicate iXBRL layout.
_BUSINESS_BODY = b"Business operations content. " * 200
_RISK_BODY = b"Risk factor disclosure content. " * 200
MINIMAL_HTML: bytes = (
    b"<!DOCTYPE html><html><head><title>Test</title></head><body>"
    b"<p>Cover page. United States SEC. Washington D.C.</p>"
    b"<p>Item 1.</p>"
    b"<p>Item 1A.</p>"
    b"<div>Item 1.\xc2\xa0\xc2\xa0\xc2\xa0\xc2\xa0Business</div>"
    b"<p>" + _BUSINESS_BODY + b"</p>"
    b"<table>"
    b"<tr><th>Region</th><th>Revenue</th></tr>"
    b"<tr><td>Americas</td><td>100</td></tr>"
    b"</table>"
    b"<div>Item 1A.\xc2\xa0\xc2\xa0\xc2\xa0\xc2\xa0Risk Factors</div>"
    b"<p>" + _RISK_BODY + b"</p>"
    b"</body></html>"
)


def _write_manifest(
    tmp_path: Path,
    overrides: dict[str, str] | None = None,
    content: bytes = MINIMAL_HTML,
    doc_name: str = "primary.html",
) -> Path:
    """Write a manifest.json and its primary document to tmp_path."""
    raw_dir = tmp_path / "raw" / "AAPL" / "10-K" / "FY2023"
    raw_dir.mkdir(parents=True)
    (raw_dir / doc_name).write_bytes(content)
    manifest: dict[str, str] = dict(SAMPLE_MANIFEST)
    manifest["primary_document"] = doc_name
    manifest["document_extension"] = Path(doc_name).suffix.lower()
    if overrides:
        manifest.update(overrides)
    manifest_path = raw_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    return manifest_path


def _make_extracted_json(
    tmp_path: Path,
    total_chars: int = 200_000,
    blocks: list[dict[str, Any]] | None = None,
) -> Path:
    """Write a synthetic extracted.json to tmp_path for validate_extraction tests."""
    if blocks is None:
        blocks = [
            {
                "block_index": 0,
                "block_type": "section",
                "section_label": "Item 1. Business",
                "item_number": "1",
                "item_suffix": None,
                "page_number": None,
                "text": "A" * total_chars,
                "char_count": total_chars,
            }
        ]
    data: dict[str, Any] = {
        "ticker": "AAPL",
        "cik": "0000320193",
        "company_name": "Apple Inc.",
        "form_type": "10-K",
        "fiscal_year": "FY2023",
        "accession_number": "0000320193-23-000106",
        "source_document": "primary.html",
        "document_extension": ".html",
        "extraction_method": "html_beautifulsoup",
        "extracted_at": "2026-01-01T00:00:00+00:00",
        "total_chars": total_chars,
        "total_blocks": len(blocks),
        "blocks": blocks,
    }
    path = tmp_path / "extracted.json"
    path.write_text(json.dumps(data))
    return path


# ---------------------------------------------------------------------------
# TestExtractText
# ---------------------------------------------------------------------------


class TestExtractText:
    def test_html_extraction_creates_extracted_json(self, tmp_path: Path) -> None:
        manifest_path = _write_manifest(tmp_path)
        result = extract_text(manifest_path, tmp_path / "processed")
        assert result.name == "extracted.json"
        assert result.exists()

    def test_html_output_schema_has_required_fields(self, tmp_path: Path) -> None:
        manifest_path = _write_manifest(tmp_path)
        result = extract_text(manifest_path, tmp_path / "processed")
        data: dict[str, Any] = json.loads(result.read_text())
        for field in (
            "ticker",
            "form_type",
            "fiscal_year",
            "blocks",
            "total_chars",
            "total_blocks",
            "extraction_method",
            "accession_number",
            "source_document",
        ):
            assert field in data, f"Required field missing: {field}"
        assert data["ticker"] == "AAPL"
        assert data["form_type"] == "10-K"
        assert data["extraction_method"] == "html_beautifulsoup"
        assert isinstance(data["blocks"], list)

    def test_html_sections_detected_with_correct_labels(self, tmp_path: Path) -> None:
        manifest_path = _write_manifest(tmp_path)
        result = extract_text(manifest_path, tmp_path / "processed")
        data: dict[str, Any] = json.loads(result.read_text())
        labels = [str(b["section_label"]) for b in data["blocks"]]
        assert any(
            "Business" in lbl for lbl in labels
        ), f"Item 1 Business block not found. Labels: {labels}"
        assert any(
            "Risk" in lbl for lbl in labels
        ), f"Item 1A Risk Factors block not found. Labels: {labels}"

    def test_html_table_converted_to_pipe_delimited_text(self, tmp_path: Path) -> None:
        manifest_path = _write_manifest(tmp_path)
        result = extract_text(manifest_path, tmp_path / "processed")
        data: dict[str, Any] = json.loads(result.read_text())
        all_text = " ".join(str(b["text"]) for b in data["blocks"])
        assert " | " in all_text, "Table pipe delimiter not found in extracted text"
        assert "Americas" in all_text
        assert "Region" in all_text

    def test_extract_text_is_idempotent(self, tmp_path: Path) -> None:
        manifest_path = _write_manifest(tmp_path)
        processed = tmp_path / "processed"
        result1 = extract_text(manifest_path, processed)
        mtime1 = result1.stat().st_mtime
        result2 = extract_text(manifest_path, processed)
        assert result1 == result2
        assert result2.stat().st_mtime == mtime1

    def test_pdf_dispatches_to_pdfplumber(self, tmp_path: Path) -> None:
        manifest_path = _write_manifest(
            tmp_path, doc_name="primary.pdf", content=b"%PDF-1.4\n"
        )
        processed = tmp_path / "processed"

        mock_page = MagicMock()
        mock_page.extract_text.return_value = "A" * 200
        mock_ctx = MagicMock()
        mock_ctx.__enter__ = MagicMock(return_value=mock_ctx)
        mock_ctx.__exit__ = MagicMock(return_value=False)
        mock_ctx.pages = [mock_page]
        mock_pp = MagicMock()
        mock_pp.open.return_value = mock_ctx

        with patch.dict(sys.modules, {"pdfplumber": mock_pp}):
            result = extract_text(manifest_path, processed)

        mock_pp.open.assert_called_once()
        assert result.exists()
        data: dict[str, Any] = json.loads(result.read_text())
        assert "pdf" in data["extraction_method"]

    def test_pdf_pymupdf_fallback_for_low_char_page(self, tmp_path: Path) -> None:
        manifest_path = _write_manifest(
            tmp_path, doc_name="primary.pdf", content=b"%PDF-1.4\n"
        )
        processed = tmp_path / "processed"

        # pdfplumber returns too few chars — triggers PyMuPDF fallback
        mock_page = MagicMock()
        mock_page.extract_text.return_value = "short"
        mock_ctx = MagicMock()
        mock_ctx.__enter__ = MagicMock(return_value=mock_ctx)
        mock_ctx.__exit__ = MagicMock(return_value=False)
        mock_ctx.pages = [mock_page]
        mock_pp = MagicMock()
        mock_pp.open.return_value = mock_ctx

        mock_fitz_page = MagicMock()
        mock_fitz_page.get_text.return_value = "B" * 200
        mock_fitz_doc = MagicMock()
        mock_fitz_doc.__enter__ = MagicMock(return_value=mock_fitz_doc)
        mock_fitz_doc.__exit__ = MagicMock(return_value=False)
        mock_fitz_doc.__getitem__ = MagicMock(return_value=mock_fitz_page)
        mock_fitz = MagicMock()
        mock_fitz.open.return_value = mock_fitz_doc

        with patch.dict(sys.modules, {"pdfplumber": mock_pp, "fitz": mock_fitz}):
            result = extract_text(manifest_path, processed)

        data: dict[str, Any] = json.loads(result.read_text())
        assert data["blocks"][0]["extraction_method_page"] == "pymupdf"
        assert "pymupdf" in data["extraction_method"]


# ---------------------------------------------------------------------------
# TestValidateExtraction
# ---------------------------------------------------------------------------


class TestValidateExtraction:
    def test_valid_extraction_passes(self, tmp_path: Path) -> None:
        path = _make_extracted_json(tmp_path, total_chars=200_000)
        assert validate_extraction(path) is True

    def test_low_char_count_fails(self, tmp_path: Path) -> None:
        path = _make_extracted_json(tmp_path, total_chars=10_000)
        assert validate_extraction(path) is False

    def test_no_item_sections_fails(self, tmp_path: Path) -> None:
        blocks: list[dict[str, Any]] = [
            {
                "block_index": 0,
                "block_type": "section",
                "section_label": "cover",
                "item_number": None,
                "item_suffix": None,
                "page_number": None,
                "text": "A" * 200_000,
                "char_count": 200_000,
            }
        ]
        path = _make_extracted_json(tmp_path, total_chars=200_000, blocks=blocks)
        assert validate_extraction(path) is False

    def test_missing_file_fails(self, tmp_path: Path) -> None:
        assert validate_extraction(tmp_path / "nonexistent.json") is False


# ---------------------------------------------------------------------------
# TestBuildSectionBlocks
# ---------------------------------------------------------------------------


class TestBuildSectionBlocks:
    def test_cover_block_created_before_first_section(self) -> None:
        lines = ["Cover page content.", "Address info."]
        blocks = _build_section_blocks(lines)
        assert len(blocks) == 1
        assert blocks[0]["section_label"] == "cover"
        assert blocks[0]["item_number"] is None
        assert "Cover page content." in str(blocks[0]["text"])

    def test_toc_stubs_filtered_out(self) -> None:
        # "Item 1." with nothing after the dot is a TOC stub — not a section header
        lines = [
            "Item 1.",
            "Item 1A.",
            "Item 1.\xa0\xa0\xa0\xa0Business",
            "Business body text.",
        ]
        blocks = _build_section_blocks(lines)
        labels = [b["section_label"] for b in blocks]
        # No block should have a label that is just a bare stub
        assert "Item 1." not in labels
        assert "Item 1A." not in labels

    def test_section_item_number_extracted(self) -> None:
        lines = ["Item 1.\xa0\xa0\xa0\xa0Business", "Business body text."]
        blocks = _build_section_blocks(lines)
        item_blocks = [b for b in blocks if b["item_number"] is not None]
        assert len(item_blocks) == 1
        assert item_blocks[0]["item_number"] == "1"
        assert item_blocks[0]["item_suffix"] is None

    def test_item_suffix_extracted(self) -> None:
        lines = ["Item 1A.\xa0\xa0\xa0\xa0Risk Factors", "Risk factor text."]
        blocks = _build_section_blocks(lines)
        item_blocks = [b for b in blocks if b["item_number"] is not None]
        assert len(item_blocks) == 1
        assert item_blocks[0]["item_number"] == "1A"
        assert item_blocks[0]["item_suffix"] == "A"

    def test_multiple_sections_produce_correct_block_count(self) -> None:
        lines = [
            "Cover text here.",
            "Item 1.\xa0Business",
            "Business text.",
            "Item 1A.\xa0Risk Factors",
            "Risk text.",
        ]
        blocks = _build_section_blocks(lines)
        # cover + Item 1 + Item 1A = 3 blocks
        assert len(blocks) == 3
        assert blocks[0]["section_label"] == "cover"
        assert blocks[1]["item_number"] == "1"
        assert blocks[2]["item_number"] == "1A"

    def test_toc_table_rows_not_section_blocks(self) -> None:
        # After table conversion, TOC rows look like "Item 1. | Business | 1".
        # The (?!\|) lookahead in _SECTION_HEADER_RE must reject these so they
        # don't create empty duplicate sections before the real body sections.
        lines = [
            "Item 1. | Business | 1",
            "Item 1A. | Risk Factors | 5",
            "Item 1.\xa0\xa0\xa0\xa0Business",
            "Business body text.",
        ]
        blocks = _build_section_blocks(lines)
        labels = [str(b["section_label"]) for b in blocks]
        for label in labels:
            assert (
                " | " not in label
            ), f"TOC table row was incorrectly promoted to a block: {label!r}"


# ---------------------------------------------------------------------------
# TestConvertTables
# ---------------------------------------------------------------------------


class TestConvertTables:
    def test_table_becomes_pipe_delimited_text(self) -> None:
        from bs4 import BeautifulSoup

        html = (
            "<table>"
            "<tr><th>Region</th><th>Revenue</th></tr>"
            "<tr><td>Americas</td><td>100</td></tr>"
            "</table>"
        )
        soup = BeautifulSoup(html, "lxml")
        _convert_tables(soup)
        text = soup.get_text()
        assert "Region | Revenue" in text
        assert "Americas | 100" in text

    def test_empty_table_is_removed(self) -> None:
        from bs4 import BeautifulSoup

        html = "<p>Before</p><table><tr><td></td></tr></table><p>After</p>"
        soup = BeautifulSoup(html, "lxml")
        _convert_tables(soup)
        text = soup.get_text()
        assert "Before" in text
        assert "After" in text
        assert " | " not in text
