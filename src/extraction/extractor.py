"""SEC filing text extractor.

Extracts text from downloaded SEC filings (HTML or PDF) and writes extracted.json
with section-level blocks for consumption by the chunking pipeline.
"""

from __future__ import annotations

import json
import logging
import re
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_MIN_TOTAL_CHARS = 50_000

# Matches body section headers that include a title: "Item 1.    Business"
# [\s\xa0]+ captures non-breaking spaces used in iXBRL filings.
# (?!\|) rejects pipe-delimited TOC table rows like "Item 1. | Business | 1"
# that are produced when the TOC is rendered as an HTML table and converted.
_SECTION_HEADER_RE = re.compile(
    r"^Item\s+(\d+[A-Z]?)\.[\s\xa0]+(?!\|)(.+)$",
    re.IGNORECASE,
)

# Matches TOC stub lines: "Item 1." or "Item 9A." with nothing after the dot
_TOC_STUB_RE = re.compile(r"^Item\s+\d+[A-Z]?\.\s*$", re.IGNORECASE)

# Short noise lines to discard: pure digits, dashes, em/en-dashes, or whitespace ≤ 6 chars
_NOISE_LINE_RE = re.compile(r"^[\d\-—–\s]{1,6}$")


def extract_text(manifest_path: Path, processed_root: Path) -> Path:
    """Extract text from a SEC filing and write extracted.json.

    Reads manifest.json to locate the primary document and determine its format.
    Dispatches to HTML or PDF extraction based on document_extension.
    Writes extracted.json with section-level blocks ready for chunking.

    Idempotent: if extracted.json already exists, returns its path immediately.

    Args:
        manifest_path: Path to the filing manifest.json written by download_filing().
        processed_root: Root directory for extracted text storage.

    Returns:
        Path to the written extracted.json file.

    Raises:
        RuntimeError: If the manifest is invalid, the document is missing, or
            extraction fails.
    """
    if not manifest_path.exists():
        raise RuntimeError(f"Manifest not found: {manifest_path}")

    try:
        manifest: dict[str, Any] = json.loads(manifest_path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(f"Cannot read manifest {manifest_path}: {exc}") from exc

    ticker: str = manifest["ticker"]
    form_type: str = manifest["form_type"]
    fiscal_year: str = manifest["fiscal_year"]

    output_dir = processed_root / ticker / form_type / fiscal_year
    output_dir.mkdir(parents=True, exist_ok=True)
    extracted_path = output_dir / "extracted.json"

    if extracted_path.exists():
        logger.info(
            "Already extracted: %s %s %s — skipping", ticker, form_type, fiscal_year
        )
        return extracted_path

    logger.info("Extracting %s %s %s", ticker, form_type, fiscal_year)

    doc_name: str = manifest.get("primary_document", "")
    doc_path = manifest_path.parent / doc_name
    ext: str = manifest.get("document_extension", Path(doc_name).suffix).lower()

    if not doc_path.exists():
        raise RuntimeError(f"Primary document not found: {doc_path}")

    if ext in (".htm", ".html"):
        blocks, method = _extract_html(doc_path)
    elif ext == ".pdf":
        blocks, method = _extract_pdf(doc_path)
    else:
        raise RuntimeError(f"Unsupported document extension {ext!r} for {doc_path}")

    total_chars = sum(int(b["char_count"]) for b in blocks)
    logger.info(
        "Extracted %d blocks, %d total chars via %s", len(blocks), total_chars, method
    )

    result: dict[str, Any] = {
        "ticker": ticker,
        "cik": manifest.get("cik", ""),
        "company_name": manifest.get("company_name", ""),
        "form_type": form_type,
        "fiscal_year": fiscal_year,
        "accession_number": manifest.get("accession_number", ""),
        "source_document": doc_name,
        "document_extension": ext,
        "extraction_method": method,
        "extracted_at": datetime.now(UTC).isoformat(),
        "total_chars": total_chars,
        "total_blocks": len(blocks),
        "blocks": blocks,
    }

    extracted_path.write_text(json.dumps(result, indent=2))
    return extracted_path


def validate_extraction(extracted_path: Path) -> bool:
    """Validate that extraction output is suitable for chunking.

    Checks (in order):
    1. extracted.json exists and is valid JSON
    2. Required top-level fields are present
    3. total_chars >= 50,000
    4. blocks list is non-empty
    5. At least one block has a non-null item_number (sections were detected)

    Args:
        extracted_path: Path to the extracted.json file.

    Returns:
        True if extraction quality is acceptable.
    """
    if not extracted_path.exists():
        logger.warning("Extracted file not found: %s", extracted_path)
        return False

    try:
        data: dict[str, Any] = json.loads(extracted_path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Cannot read extracted file %s: %s", extracted_path, exc)
        return False

    for field in ("ticker", "form_type", "fiscal_year", "blocks", "total_chars"):
        if field not in data:
            logger.warning("Required field %r missing from %s", field, extracted_path)
            return False

    total_chars: int = data["total_chars"]
    if total_chars < _MIN_TOTAL_CHARS:
        logger.warning(
            "Extraction appears incomplete: %d chars < %d minimum (%s)",
            total_chars,
            _MIN_TOTAL_CHARS,
            extracted_path,
        )
        return False

    blocks: list[dict[str, Any]] = data["blocks"]
    if not blocks:
        logger.warning("No blocks found in %s", extracted_path)
        return False

    has_sections = any(b.get("item_number") is not None for b in blocks)
    if not has_sections:
        logger.warning(
            "No Item sections detected in %s — extraction may have failed",
            extracted_path,
        )
        return False

    for block in blocks:
        if block.get("char_count", 1) == 0:
            logger.warning(
                "Block %d (%s) has zero chars in %s",
                block.get("block_index", -1),
                block.get("section_label", "unknown"),
                extracted_path,
            )

    logger.info("Validation passed: %s", extracted_path)
    return True


def _extract_html(doc_path: Path) -> tuple[list[dict[str, Any]], str]:
    """Extract section-level text blocks from an HTML/iXBRL SEC filing.

    Returns:
        Tuple of (blocks, extraction_method_string).
    """
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:
        raise RuntimeError(
            "beautifulsoup4 is required for HTML extraction: "
            "pip install beautifulsoup4 lxml"
        ) from exc

    content = doc_path.read_bytes()

    # lxml correctly identifies iXBRL as XML and emits XMLParsedAsHTMLWarning;
    # suppress it because the lxml HTML parser still produces correct output.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="It looks like you're parsing an XML document"
        )
        soup = BeautifulSoup(content, "lxml")

    for tag in soup(["script", "style"]):
        tag.decompose()

    # Remove the iXBRL hidden block that contains XBRL metadata (not visible text)
    hidden_div = soup.find("div", style=re.compile(r"display\s*:\s*none", re.I))
    if hidden_div:
        hidden_div.decompose()

    _convert_tables(soup)

    raw_text = soup.get_text(separator="\n", strip=True)
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    blocks = _build_section_blocks(lines)
    return blocks, "html_beautifulsoup"


def _extract_pdf(doc_path: Path) -> tuple[list[dict[str, Any]], str]:
    """Extract page-level text blocks from a PDF SEC filing.

    Uses pdfplumber as the primary extractor. Falls back to PyMuPDF (fitz) for
    pages yielding fewer than 50 characters — a signal of scan-heavy or complex
    layout pages.

    Returns:
        Tuple of (blocks, extraction_method_string).
    """
    try:
        import pdfplumber
    except ImportError as exc:
        raise RuntimeError(
            "pdfplumber is required for PDF extraction: pip install pdfplumber"
        ) from exc

    blocks: list[dict[str, Any]] = []
    fitz_used = False

    with pdfplumber.open(doc_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text: str = page.extract_text() or ""
            method_used = "pdfplumber"

            if len(text.strip()) < 50:
                text = _extract_pdf_page_fitz(doc_path, page_num - 1)
                method_used = "pymupdf"
                fitz_used = True

            cleaned = _collapse_blank_lines(text)
            blocks.append(
                {
                    "block_index": page_num - 1,
                    "block_type": "page",
                    "section_label": None,
                    "item_number": None,
                    "item_suffix": None,
                    "page_number": page_num,
                    "text": cleaned,
                    "char_count": len(cleaned),
                    "extraction_method_page": method_used,
                }
            )

    overall = "pdf_pdfplumber_pymupdf" if fitz_used else "pdf_pdfplumber"
    return blocks, overall


def _extract_pdf_page_fitz(doc_path: Path, page_index: int) -> str:
    """Extract text from a single PDF page using PyMuPDF (fitz) fallback."""
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF is required for PDF fallback extraction: pip install PyMuPDF"
        ) from exc

    with fitz.open(str(doc_path)) as doc:
        page = doc[page_index]
        return str(page.get_text())


def _convert_tables(soup: Any) -> None:
    """Replace HTML <table> elements with pipe-delimited plain text in-place.

    Rows with at least one non-empty cell become "cell1 | cell2 | ..." lines.
    Tables where all rows are empty are removed entirely.
    """
    from bs4 import NavigableString

    for table in soup.find_all("table"):
        rows: list[str] = []
        for tr in table.find_all("tr"):
            cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            table.replace_with(NavigableString("\n" + "\n".join(rows) + "\n"))
        else:
            table.decompose()


def _build_section_blocks(lines: list[str]) -> list[dict[str, Any]]:
    """Group extracted text lines into section blocks by Item header detection.

    Content before the first body Item header becomes a 'cover' block.
    TOC stub lines (e.g., "Item 1." with no title text) are discarded.
    """
    blocks: list[dict[str, Any]] = []
    current_label: str = "cover"
    current_item_number: str | None = None
    current_item_suffix: str | None = None
    current_lines: list[str] = []

    for line in lines:
        if _TOC_STUB_RE.match(line):
            continue

        m = _SECTION_HEADER_RE.match(line)
        if m:
            # Flush the previous block (skip empty pre-section cover)
            if current_lines or current_label != "cover":
                text = _collapse_blank_lines("\n".join(current_lines))
                blocks.append(
                    _make_block(
                        len(blocks),
                        current_label,
                        current_item_number,
                        current_item_suffix,
                        text,
                    )
                )
            item_raw: str = m.group(1)
            current_label = re.sub(r" {2,}", " ", line.strip().replace("\xa0", " "))
            current_item_number = item_raw
            current_item_suffix = item_raw[-1] if item_raw[-1].isalpha() else None
            current_lines = []
        elif not _NOISE_LINE_RE.match(line):
            current_lines.append(line)

    # Flush the final block
    if current_lines or current_label != "cover":
        text = _collapse_blank_lines("\n".join(current_lines))
        blocks.append(
            _make_block(
                len(blocks),
                current_label,
                current_item_number,
                current_item_suffix,
                text,
            )
        )

    return blocks


def _make_block(
    index: int,
    label: str,
    item_number: str | None,
    item_suffix: str | None,
    text: str,
) -> dict[str, Any]:
    return {
        "block_index": index,
        "block_type": "section",
        "section_label": label,
        "item_number": item_number,
        "item_suffix": item_suffix,
        "page_number": None,
        "text": text,
        "char_count": len(text),
    }


def _collapse_blank_lines(text: str) -> str:
    """Collapse runs of 3+ consecutive blank lines down to two newlines."""
    return re.sub(r"\n{3,}", "\n\n", text).strip()
