"""SEC EDGAR filing downloader.

Downloads primary filing documents (not exhibits) for configured companies.
Writes manifest.json alongside each downloaded file for pipeline idempotency.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from sec_edgar_downloader import Downloader

from src.config import CompanyConfig, FilingTarget

logger = logging.getLogger(__name__)

_EDGAR_COMPANY = os.environ.get("EDGAR_COMPANY", "EarningsIQ")
_EDGAR_EMAIL = os.environ.get("EDGAR_EMAIL", "research@earningsiq.local")

# Recognized primary document extensions, tried in this order during heuristic fallback
_PRIMARY_EXTENSIONS = (".htm", ".html", ".pdf")

# Exhibit identification: type-based (preferred) and filename-based (heuristic fallback)
_EXHIBIT_TYPE_PREFIXES = ("EX-", "EX ")
_EXHIBIT_FILENAME_PREFIXES = ("ex-", "ex_")
_EXHIBIT_FILENAME_SUBSTRINGS = ("exhibit",)


def download_filing(
    company: CompanyConfig,
    target: FilingTarget,
    raw_root: Path,
    form_type: str,
) -> Path:
    """Download a filing document for the given company and filing target.

    Identifies the primary document from the EDGAR filing index (not exhibits).
    Writes the document to raw_root/{ticker}/{form_type}/{fiscal_year}/.
    Writes manifest.json with full filing provenance.

    Idempotent: if manifest.json already exists for this filing, returns immediately.

    Args:
        company: Company configuration including ticker and CIK.
        target: Filing target with fiscal year and date range.
        raw_root: Root directory for raw document storage.
        form_type: SEC form type (e.g. "10-K", "10-Q").

    Returns:
        Path to the written manifest.json file.

    Raises:
        RuntimeError: If the EDGAR download fails.
        RuntimeError: If no filing is found in the specified date range.
        RuntimeError: If no primary document can be identified in the filing.
    """
    output_dir = raw_root / company.ticker / form_type / target.fiscal_year
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"

    if manifest_path.exists():
        logger.info(
            "Already downloaded: %s %s %s — skipping",
            company.ticker,
            form_type,
            target.fiscal_year,
        )
        return manifest_path

    logger.info(
        "Downloading %s %s %s (CIK %s)",
        company.ticker,
        form_type,
        target.fiscal_year,
        company.cik,
    )

    # Initialize before the with-block so they remain in scope for manifest writing.
    accession_number = ""
    dest_name = "primary.htm"
    dest_suffix = ".htm"

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        dl = Downloader(_EDGAR_COMPANY, _EDGAR_EMAIL, tmp_dir)

        try:
            dl.get(
                form_type,
                company.ticker,
                limit=1,
                after=target.date_start,
                before=target.date_end,
                download_details=True,
            )
        except Exception as exc:
            logger.error(
                "EDGAR download failed for %s %s %s: %s",
                company.ticker,
                form_type,
                target.fiscal_year,
                exc,
            )
            raise RuntimeError(
                f"EDGAR download failed for {company.ticker} {form_type} "
                f"{target.fiscal_year}"
            ) from exc

        # sec-edgar-downloader v5 layout:
        # {tmp}/sec-edgar-filings/{ticker}/{form_type}/{accession}/
        filing_root = tmp_dir / "sec-edgar-filings" / company.ticker / form_type
        if not filing_root.exists():
            raise RuntimeError(
                f"No filing found for {company.ticker} {form_type} "
                f"between {target.date_start} and {target.date_end}"
            )

        accession_dirs = sorted(p for p in filing_root.iterdir() if p.is_dir())
        if not accession_dirs:
            raise RuntimeError(
                f"No filing found for {company.ticker} {form_type} "
                f"between {target.date_start} and {target.date_end}"
            )

        filing_dir = accession_dirs[-1]
        accession_number = filing_dir.name

        details_path = filing_dir / "filing-details.json"
        primary_doc = _identify_primary_document(filing_dir, details_path, form_type)

        dest_suffix = primary_doc.suffix.lower() or ".htm"
        dest_name = f"primary{dest_suffix}"
        shutil.copy2(primary_doc, output_dir / dest_name)

    logger.info(
        "Downloaded %s %s %s → %s/%s",
        company.ticker,
        form_type,
        target.fiscal_year,
        output_dir,
        dest_name,
    )

    manifest: dict[str, str] = {
        "ticker": company.ticker,
        "cik": company.cik,
        "company_name": company.name,
        "form_type": form_type,
        "fiscal_year": target.fiscal_year,
        "date_start": target.date_start,
        "date_end": target.date_end,
        "accession_number": accession_number,
        "primary_document": dest_name,
        "document_extension": dest_suffix,
        "downloaded_at": datetime.now(UTC).isoformat(),
        "source": "sec-edgar-downloader",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))

    return manifest_path


def validate_download(manifest_path: Path) -> bool:
    """Validate that a downloaded filing is usable for extraction.

    Checks (in order):
    1. manifest.json exists and is parseable JSON
    2. primary_document field is present
    3. Primary document file exists on disk
    4. Primary document is non-empty (> 0 bytes)
    5. Primary document contains extractable text:
       - HTM/HTML/TXT: decoded char count >= 1000
       - PDF: first 64 KB contains /Font or BT operators (absent in scan-only PDFs)

    Args:
        manifest_path: Path to the filing manifest.json.

    Returns:
        True if the filing is valid and ready for extraction.
    """
    if not manifest_path.exists():
        logger.warning("Manifest not found: %s", manifest_path)
        return False

    try:
        manifest = json.loads(manifest_path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Cannot read manifest %s: %s", manifest_path, exc)
        return False

    primary_doc_name = manifest.get("primary_document")
    if not primary_doc_name:
        logger.warning("Manifest missing 'primary_document' field: %s", manifest_path)
        return False

    primary_path = manifest_path.parent / primary_doc_name
    if not primary_path.exists():
        logger.warning("Primary document missing: %s", primary_path)
        return False

    if primary_path.stat().st_size == 0:
        logger.warning("Primary document is zero bytes: %s", primary_path)
        return False

    ext = primary_path.suffix.lower()
    if ext in (".htm", ".html", ".txt"):
        sample = primary_path.read_bytes()[:65536]
        char_count = len(sample.decode("utf-8", errors="ignore").strip())
        if char_count < 1000:
            logger.warning(
                "Document appears near-empty (< 1000 chars in first 64 KB): %s",
                primary_path,
            )
            return False
    elif ext == ".pdf":
        sample = primary_path.read_bytes()[:65536]
        if b"/Font" not in sample and b"BT " not in sample:
            logger.warning(
                "PDF appears scan-only (no text operators in first 64 KB): %s",
                primary_path,
            )
            return False

    logger.info("Validation passed: %s", manifest_path)
    return True


def _identify_primary_document(
    filing_dir: Path,
    details_path: Path,
    form_type: str = "",
) -> Path:
    """Find the primary filing document, excluding exhibits.

    Primary strategy: parse filing-details.json and return the document whose
    sequence is "1" and whose type is NOT an exhibit type (EX-*).

    Fallback: return the largest non-exhibit file with a recognized extension.

    Args:
        filing_dir: Directory containing downloaded EDGAR filing files.
        details_path: Path to filing-details.json.
        form_type: Expected SEC form type for logging context.

    Returns:
        Path to the primary document.

    Raises:
        RuntimeError: If no usable primary document is found.
    """
    if details_path.exists():
        try:
            details = json.loads(details_path.read_text())
            for doc in details.get("documents", []):
                doc_type = str(doc.get("type", "")).upper()
                sequence = str(doc.get("sequence", ""))
                filename = str(doc.get("filename", ""))
                is_exhibit = doc_type.startswith(_EXHIBIT_TYPE_PREFIXES)
                if sequence == "1" and filename and not is_exhibit:
                    candidate = filing_dir / filename
                    if candidate.exists():
                        return candidate
        except (json.JSONDecodeError, KeyError, TypeError):
            pass

    # Fallback: largest non-exhibit file with a recognized extension
    candidates = [
        f
        for ext in _PRIMARY_EXTENSIONS
        for f in filing_dir.glob(f"*{ext}")
        if not _is_exhibit(f.name)
    ]
    if candidates:
        return max(candidates, key=lambda f: f.stat().st_size)

    # Last resort: any non-metadata file
    skip_names = {"filing-details.json", "full-submission.txt"}
    leftovers = [
        f for f in filing_dir.iterdir() if f.is_file() and f.name not in skip_names
    ]
    if leftovers:
        return max(leftovers, key=lambda f: f.stat().st_size)

    raise RuntimeError(f"No primary document found in {filing_dir}")


def _is_exhibit(filename: str) -> bool:
    """Return True if the filename indicates an exhibit, not the primary filing."""
    name = filename.lower()
    return name.startswith(_EXHIBIT_FILENAME_PREFIXES) or any(
        sub in name for sub in _EXHIBIT_FILENAME_SUBSTRINGS
    )
