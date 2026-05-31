"""Tests for src/chunking/chunker.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.chunking.chunker import chunk_text, validate_chunks
from src.config import ChunkConfig, CompanyConfig

_REQUIRED_CHUNK_FIELDS = {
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


def _write_extracted(tmp_path: Path) -> Path:
    """Write a minimal extracted.json with enough text to produce multiple chunks."""
    processed_dir = tmp_path / "processed" / "TEST" / "10-K" / "FY2023"
    processed_dir.mkdir(parents=True)

    long_text = ("This is test content for the business section. " * 100).strip()
    risk_text = (
        "This is risk factor content about various business risks. " * 100
    ).strip()

    data: dict[str, Any] = {
        "ticker": "TEST",
        "cik": "0000000001",
        "company_name": "Test Company Inc.",
        "form_type": "10-K",
        "fiscal_year": "FY2023",
        "accession_number": "0000000001-23-000001",
        "blocks": [
            {
                "block_index": 0,
                "section_label": "cover",
                "item_number": None,
                "item_suffix": None,
                "text": long_text,
                "char_count": len(long_text),
            },
            {
                "block_index": 1,
                "section_label": "Item 1. Business",
                "item_number": "1",
                "item_suffix": None,
                "text": long_text,
                "char_count": len(long_text),
            },
            {
                "block_index": 2,
                "section_label": "Item 1A. Risk Factors",
                "item_number": "1A",
                "item_suffix": "A",
                "text": risk_text,
                "char_count": len(risk_text),
            },
        ],
    }

    extracted_path = processed_dir / "extracted.json"
    extracted_path.write_text(json.dumps(data))
    return extracted_path


def _company() -> CompanyConfig:
    return CompanyConfig(
        ticker="TEST",
        cik="0000000001",
        name="Test Company Inc.",
        enabled=True,
        filings=[],
    )


def _chunk_config(
    name: str = "cs800_co100",
    size: int = 800,
    overlap: int = 100,
) -> ChunkConfig:
    return ChunkConfig(
        name=name,
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " "],
    )


def _load_chunks(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class TestChunkText:
    def test_chunk_count_in_expected_range(self, tmp_path: Path) -> None:
        extracted = _write_extracted(tmp_path)
        chunks_path = chunk_text(
            extracted, _company(), _chunk_config(), tmp_path / "chunks"
        )
        chunks = _load_chunks(chunks_path)
        assert 5 <= len(chunks) <= 60

    def test_all_chunks_have_required_metadata(self, tmp_path: Path) -> None:
        extracted = _write_extracted(tmp_path)
        chunks_path = chunk_text(
            extracted, _company(), _chunk_config(), tmp_path / "chunks"
        )
        for chunk in _load_chunks(chunks_path):
            missing = _REQUIRED_CHUNK_FIELDS - set(chunk.keys())
            assert not missing, f"Chunk missing fields: {missing}"

    def test_chunk_ids_are_unique(self, tmp_path: Path) -> None:
        extracted = _write_extracted(tmp_path)
        chunks_path = chunk_text(
            extracted, _company(), _chunk_config(), tmp_path / "chunks"
        )
        chunks = _load_chunks(chunks_path)
        ids = [c["chunk_id"] for c in chunks]
        assert len(set(ids)) == len(ids)

    def test_output_is_valid_jsonl(self, tmp_path: Path) -> None:
        extracted = _write_extracted(tmp_path)
        chunks_path = chunk_text(
            extracted, _company(), _chunk_config(), tmp_path / "chunks"
        )
        for line in chunks_path.read_text().splitlines():
            if line.strip():
                obj = json.loads(line)
                assert isinstance(obj, dict)

    def test_different_chunk_configs_produce_different_counts(
        self, tmp_path: Path
    ) -> None:
        extracted = _write_extracted(tmp_path)
        chunks_root = tmp_path / "chunks"
        small_config = _chunk_config("cs256_co32", 256, 32)
        large_config = _chunk_config("cs800_co100", 800, 100)
        small_path = chunk_text(extracted, _company(), small_config, chunks_root)
        large_path = chunk_text(extracted, _company(), large_config, chunks_root)
        assert len(_load_chunks(small_path)) > len(_load_chunks(large_path))

    def test_chunk_text_is_idempotent(self, tmp_path: Path) -> None:
        extracted = _write_extracted(tmp_path)
        chunks_root = tmp_path / "chunks"
        path1 = chunk_text(extracted, _company(), _chunk_config(), chunks_root)
        mtime1 = path1.stat().st_mtime_ns
        path2 = chunk_text(extracted, _company(), _chunk_config(), chunks_root)
        assert path1 == path2
        assert path1.stat().st_mtime_ns == mtime1


class TestValidateChunks:
    def _valid_chunk(self) -> dict[str, Any]:
        return {
            "chunk_id": "TEST_10-K_FY2023_0_0",
            "ticker": "TEST",
            "cik": "0000000001",
            "company_name": "Test Company Inc.",
            "form_type": "10-K",
            "fiscal_year": "FY2023",
            "accession_number": "0000000001-23-000001",
            "block_index": 0,
            "section_label": "cover",
            "item_number": None,
            "item_suffix": None,
            "chunk_index": 0,
            "text": "This is a valid chunk with meaningful content.",
            "char_count": 46,
            "chunked_at": "2026-05-30T00:00:00+00:00",
        }

    def test_valid_chunks_pass(self, tmp_path: Path) -> None:
        chunks_path = tmp_path / "chunks.jsonl"
        chunks_path.write_text(json.dumps(self._valid_chunk()) + "\n")
        assert validate_chunks(chunks_path) is True

    def test_empty_chunk_fails(self, tmp_path: Path) -> None:
        chunks_path = tmp_path / "chunks.jsonl"
        chunk = self._valid_chunk()
        chunk["text"] = ""
        chunk["char_count"] = 0
        chunks_path.write_text(json.dumps(chunk) + "\n")
        assert validate_chunks(chunks_path) is False

    def test_missing_metadata_field_fails(self, tmp_path: Path) -> None:
        chunks_path = tmp_path / "chunks.jsonl"
        chunk = self._valid_chunk()
        del chunk["ticker"]
        chunks_path.write_text(json.dumps(chunk) + "\n")
        assert validate_chunks(chunks_path) is False
