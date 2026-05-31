"""SEC filing text chunker.

Splits extracted text into overlapping chunks using RecursiveCharacterTextSplitter.
Attaches full provenance metadata to every chunk.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import ChunkConfig, CompanyConfig

logger = logging.getLogger(__name__)


def chunk_text(
    extracted_path: Path,
    company: CompanyConfig,
    chunk_config: ChunkConfig,
    chunks_root: Path,
) -> Path:
    """Chunk extracted filing text into overlapping segments with metadata.

    Splits each extracted block independently so chunk boundaries never cross
    section lines. Attaches full provenance metadata to every chunk.
    Writes output to chunks_cs{chunk_size}_co{chunk_overlap}.jsonl.

    Idempotent: if the JSONL file already exists, returns its path immediately.

    Args:
        extracted_path: Path to extracted.json from the extraction stage.
        company: Company configuration for metadata attachment.
        chunk_config: Chunking parameters (size, overlap, separators).
        chunks_root: Root directory for chunk JSONL storage.

    Returns:
        Path to the written .jsonl file.
    """
    if not extracted_path.exists():
        raise RuntimeError(f"Extracted file not found: {extracted_path}")

    try:
        data: dict[str, Any] = json.loads(extracted_path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(
            f"Cannot read extracted file {extracted_path}: {exc}"
        ) from exc

    form_type: str = data["form_type"]
    fiscal_year: str = data["fiscal_year"]
    accession_number: str = data.get("accession_number", "")

    output_dir = chunks_root / company.ticker / form_type / fiscal_year
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = (
        f"chunks_cs{chunk_config.chunk_size}_co{chunk_config.chunk_overlap}.jsonl"
    )
    output_path = output_dir / filename

    if output_path.exists():
        logger.info(
            "Already chunked: %s %s %s %s — skipping",
            company.ticker,
            form_type,
            fiscal_year,
            filename,
        )
        return output_path

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_config.chunk_size,
        chunk_overlap=chunk_config.chunk_overlap,
        separators=chunk_config.separators,
    )

    chunked_at = datetime.now(UTC).isoformat()
    total_chunks = 0

    with output_path.open("w", encoding="utf-8") as f:
        for block in data.get("blocks", []):
            block_index: int = block["block_index"]
            section_label: str | None = block.get("section_label")
            item_number: str | None = block.get("item_number")
            item_suffix: str | None = block.get("item_suffix")
            text: str = block.get("text", "")

            if not text.strip():
                continue

            splits = splitter.split_text(text)

            for chunk_index, split in enumerate(splits):
                chunk_id = (
                    f"{company.ticker}_{form_type}_{fiscal_year}"
                    f"_{block_index}_{chunk_index}"
                )
                record: dict[str, Any] = {
                    "chunk_id": chunk_id,
                    "ticker": company.ticker,
                    "cik": company.cik,
                    "company_name": company.name,
                    "form_type": form_type,
                    "fiscal_year": fiscal_year,
                    "accession_number": accession_number,
                    "block_index": block_index,
                    "section_label": section_label,
                    "item_number": item_number,
                    "item_suffix": item_suffix,
                    "chunk_index": chunk_index,
                    "text": split,
                    "char_count": len(split),
                    "chunked_at": chunked_at,
                }
                f.write(json.dumps(record) + "\n")
                total_chunks += 1

    logger.info(
        "Chunked %s %s %s → %d chunks → %s",
        company.ticker,
        form_type,
        fiscal_year,
        total_chunks,
        output_path,
    )
    return output_path


def validate_chunks(chunks_path: Path) -> bool:
    """Validate chunking output quality.

    Checks (in order):
    1. File exists
    2. All lines are valid JSON
    3. Total chunks > 0
    4. All required metadata fields present on every chunk
    5. No chunk has empty text
    6. All chunk_ids are unique

    Warns (does not fail) when any chunk has char_count < 50.

    Args:
        chunks_path: Path to the chunk .jsonl file.

    Returns:
        True if all chunks are valid and complete.
    """
    if not chunks_path.exists():
        logger.warning("Chunks file not found: %s", chunks_path)
        return False

    chunks: list[dict[str, Any]] = []

    try:
        for line_num, line in enumerate(
            chunks_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            line = line.strip()
            if not line:
                continue
            try:
                chunks.append(json.loads(line))
            except json.JSONDecodeError as exc:
                logger.warning(
                    "Invalid JSON on line %d of %s: %s", line_num, chunks_path, exc
                )
                return False
    except OSError as exc:
        logger.warning("Cannot read chunks file %s: %s", chunks_path, exc)
        return False

    if not chunks:
        logger.warning("No chunks found in %s", chunks_path)
        return False

    required_fields = {
        "chunk_id",
        "ticker",
        "cik",
        "company_name",
        "form_type",
        "fiscal_year",
        "accession_number",
        "block_index",
        "section_label",
        "item_number",
        "item_suffix",
        "chunk_index",
        "text",
        "char_count",
        "chunked_at",
    }

    chunk_ids: list[str] = []

    for i, chunk in enumerate(chunks):
        missing = required_fields - set(chunk.keys())
        if missing:
            logger.warning(
                "Chunk %d missing required fields: %s in %s", i, missing, chunks_path
            )
            return False

        if not chunk.get("text", ""):
            logger.warning("Chunk %d has empty text in %s", i, chunks_path)
            return False

        if chunk.get("char_count", 0) == 0:
            logger.warning("Chunk %d has zero char_count in %s", i, chunks_path)
            return False

        chunk_ids.append(chunk["chunk_id"])

    if len(set(chunk_ids)) != len(chunk_ids):
        logger.warning("Duplicate chunk_ids found in %s", chunks_path)
        return False

    short_count = sum(1 for c in chunks if c.get("char_count", 0) < 50)
    if short_count:
        logger.warning("%d chunks with char_count < 50 in %s", short_count, chunks_path)

    logger.info("Chunks validation passed: %s (%d chunks)", chunks_path, len(chunks))
    return True
