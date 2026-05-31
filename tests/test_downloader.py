"""Tests for src/ingestion/downloader.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.config import CompanyConfig, FilingConfig, FilingTarget
from src.ingestion.downloader import (
    _identify_primary_document,
    _is_exhibit,
    download_filing,
    validate_download,
)

# ---------------------------------------------------------------------------
# Fixtures and shared helpers
# ---------------------------------------------------------------------------

ACCESSION = "0000320193-23-000106"
FORM_TYPE = "10-K"
SAMPLE_HTML = b"<html><body>" + b"A" * 5000 + b"</body></html>"

AAPL = CompanyConfig(
    ticker="AAPL",
    cik="0000320193",
    name="Apple Inc.",
    enabled=True,
    filings=[
        FilingConfig(
            form_type=FORM_TYPE,
            targets=[
                FilingTarget(
                    fiscal_year="FY2023",
                    date_start="2023-01-01",
                    date_end="2023-12-31",
                    enabled=True,
                )
            ],
        )
    ],
)
TARGET = AAPL.filings[0].targets[0]


def _make_fake_edgar_download(
    staging: Path,
    ticker: str,
    form_type: str,
    accession: str,
    primary_filename: str,
    primary_content: bytes,
    extra_files: dict[str, bytes] | None = None,
    details_override: dict[str, Any] | None = None,
) -> None:
    """Create the folder structure that sec-edgar-downloader v5 produces."""
    filing_dir = staging / "sec-edgar-filings" / ticker / form_type / accession
    filing_dir.mkdir(parents=True)
    (filing_dir / primary_filename).write_bytes(primary_content)
    for name, content in (extra_files or {}).items():
        (filing_dir / name).write_bytes(content)
    details: dict[str, Any] = details_override or {
        "documents": [
            {"sequence": "1", "filename": primary_filename, "type": form_type}
        ]
    }
    (filing_dir / "filing-details.json").write_text(json.dumps(details))


def _edgar_patcher(
    primary_filename: str = "aapl-20230930.htm",
    primary_content: bytes = SAMPLE_HTML,
    accession: str = ACCESSION,
    extra_files: dict[str, bytes] | None = None,
    details_override: dict[str, Any] | None = None,
) -> Any:
    """Return a context manager that patches Downloader with a fake EDGAR download."""
    captured: list[Path] = []

    def _init(company: str, email: str, download_folder: Any) -> MagicMock:
        captured.append(Path(str(download_folder)))
        instance = MagicMock()

        def _get(form_type: str, ticker: str, **kwargs: Any) -> None:
            _make_fake_edgar_download(
                captured[-1],
                ticker,
                form_type,
                accession,
                primary_filename,
                primary_content,
                extra_files,
                details_override,
            )

        instance.get.side_effect = _get
        return instance

    return patch("src.ingestion.downloader.Downloader", side_effect=_init)


# ---------------------------------------------------------------------------
# TestDownloadFiling
# ---------------------------------------------------------------------------


class TestDownloadFiling:
    def test_manifest_written_on_success(self, tmp_path: Path) -> None:
        with _edgar_patcher():
            result = download_filing(AAPL, TARGET, tmp_path / "raw", FORM_TYPE)
        assert result.name == "manifest.json"
        assert result.exists()

    def test_primary_document_identified_not_exhibit(self, tmp_path: Path) -> None:
        # Fake filing includes a primary doc and an exhibit — only primary must be selected
        details: dict[str, Any] = {
            "documents": [
                {"sequence": "1", "filename": "aapl-20230930.htm", "type": "10-K"},
                {"sequence": "2", "filename": "ex-10-1.htm", "type": "EX-10.1"},
            ]
        }
        with _edgar_patcher(
            primary_filename="aapl-20230930.htm",
            extra_files={"ex-10-1.htm": b"<html>exhibit content</html>"},
            details_override=details,
        ):
            result = download_filing(AAPL, TARGET, tmp_path / "raw", FORM_TYPE)

        data = json.loads(result.read_text())
        primary = data["primary_document"]
        assert not any(pat in primary.lower() for pat in ("ex-", "exhibit"))

    def test_manifest_contains_required_fields(self, tmp_path: Path) -> None:
        with _edgar_patcher():
            result = download_filing(AAPL, TARGET, tmp_path / "raw", FORM_TYPE)

        data = json.loads(result.read_text())
        for field in (
            "ticker",
            "cik",
            "company_name",
            "form_type",
            "fiscal_year",
            "date_start",
            "date_end",
            "accession_number",
            "primary_document",
            "downloaded_at",
            "source",
        ):
            assert field in data, f"Required field missing from manifest: {field}"

        assert data["ticker"] == "AAPL"
        assert data["form_type"] == "10-K"
        assert data["fiscal_year"] == "FY2023"
        assert data["accession_number"] == ACCESSION


# ---------------------------------------------------------------------------
# TestValidateDownload
# ---------------------------------------------------------------------------


class TestValidateDownload:
    def test_valid_pdf_passes(self, tmp_path: Path) -> None:
        primary = tmp_path / "primary.htm"
        primary.write_bytes(SAMPLE_HTML)
        manifest = tmp_path / "manifest.json"
        manifest.write_text(json.dumps({"primary_document": "primary.htm"}))
        assert validate_download(manifest) is True

    def test_missing_pdf_fails(self, tmp_path: Path) -> None:
        manifest = tmp_path / "manifest.json"
        manifest.write_text(json.dumps({"primary_document": "primary.htm"}))
        # primary.htm deliberately not created
        assert validate_download(manifest) is False

    def test_zero_byte_pdf_fails(self, tmp_path: Path) -> None:
        primary = tmp_path / "primary.htm"
        primary.write_bytes(b"")
        manifest = tmp_path / "manifest.json"
        manifest.write_text(json.dumps({"primary_document": "primary.htm"}))
        assert validate_download(manifest) is False

    def test_scan_only_pdf_fails(self, tmp_path: Path) -> None:
        # A PDF without /Font or BT operators simulates a scan-only (image-only) PDF
        primary = tmp_path / "primary.pdf"
        primary.write_bytes(b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n")
        manifest = tmp_path / "manifest.json"
        manifest.write_text(json.dumps({"primary_document": "primary.pdf"}))
        assert validate_download(manifest) is False


# ---------------------------------------------------------------------------
# TestIdentifyPrimaryDocument (internal helper — tested directly for coverage)
# ---------------------------------------------------------------------------


class TestIdentifyPrimaryDocument:
    def test_sequence_1_doc_preferred(self, tmp_path: Path) -> None:
        (tmp_path / "aapl-20230930.htm").write_bytes(SAMPLE_HTML)
        (tmp_path / "ex-10-1.htm").write_bytes(b"<html>exhibit</html>")
        details = {
            "documents": [
                {"sequence": "1", "filename": "aapl-20230930.htm", "type": "10-K"},
                {"sequence": "2", "filename": "ex-10-1.htm", "type": "EX-10.1"},
            ]
        }
        details_path = tmp_path / "filing-details.json"
        details_path.write_text(json.dumps(details))
        result = _identify_primary_document(tmp_path, details_path)
        assert result.name == "aapl-20230930.htm"

    def test_exhibit_type_skipped(self, tmp_path: Path) -> None:
        # Only an exhibit in documents list — falls through to heuristic
        (tmp_path / "ex-10-1.htm").write_bytes(b"<html>ex</html>")
        (tmp_path / "aapl-20230930.htm").write_bytes(SAMPLE_HTML)
        details = {
            "documents": [
                {"sequence": "1", "filename": "ex-10-1.htm", "type": "EX-10.1"},
            ]
        }
        details_path = tmp_path / "filing-details.json"
        details_path.write_text(json.dumps(details))
        result = _identify_primary_document(tmp_path, details_path)
        # Heuristic picks largest non-exhibit htm — aapl-20230930.htm
        assert result.name == "aapl-20230930.htm"

    def test_raises_when_no_document_found(self, tmp_path: Path) -> None:
        details_path = tmp_path / "filing-details.json"
        details_path.write_text(json.dumps({"documents": []}))
        with pytest.raises(RuntimeError, match="No primary document found"):
            _identify_primary_document(tmp_path, details_path)


# ---------------------------------------------------------------------------
# TestIsExhibit
# ---------------------------------------------------------------------------


class TestIsExhibit:
    def test_ex_dash_prefix(self) -> None:
        assert _is_exhibit("ex-10-1.htm") is True

    def test_ex_underscore_prefix(self) -> None:
        assert _is_exhibit("ex_99_1.htm") is True

    def test_exhibit_in_name(self) -> None:
        assert _is_exhibit("exhibit10-1.htm") is True

    def test_primary_doc_not_exhibit(self) -> None:
        assert _is_exhibit("aapl-20230930.htm") is False

    def test_full_10k_not_exhibit(self) -> None:
        assert _is_exhibit("aapl-10k-2023.htm") is False
