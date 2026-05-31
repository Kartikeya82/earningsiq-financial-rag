"""Tests for src/embeddings/embedder.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np

from src.config import ChunkConfig, CompanyConfig, EmbeddingConfig
from src.embeddings.embedder import embed_chunks, validate_embeddings

_DIM = 768
_RNG = np.random.default_rng(seed=42)

_REQUIRED_EMBEDDING_FIELDS = {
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
    "embedding",
    "embedded_at",
}


def _write_chunks(tmp_path: Path, n: int = 5) -> Path:
    chunks_dir = tmp_path / "chunks" / "TEST" / "10-K" / "FY2023"
    chunks_dir.mkdir(parents=True)
    path = chunks_dir / "chunks_cs800_co100.jsonl"
    records = [
        {
            "chunk_id": f"TEST_10-K_FY2023_0_{i}",
            "ticker": "TEST",
            "cik": "0000000001",
            "company_name": "Test Company Inc.",
            "form_type": "10-K",
            "fiscal_year": "FY2023",
            "accession_number": "0000000001-23-000001",
            "block_index": 0,
            "section_label": "Item 1. Business",
            "item_number": "1",
            "item_suffix": None,
            "chunk_index": i,
            "text": f"Chunk text number {i} with enough content to embed.",
            "char_count": 50,
            "chunked_at": "2026-05-30T00:00:00+00:00",
        }
        for i in range(n)
    ]
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


def _company() -> CompanyConfig:
    return CompanyConfig(
        ticker="TEST",
        cik="0000000001",
        name="Test Company Inc.",
        enabled=True,
        filings=[],
    )


def _chunk_config() -> ChunkConfig:
    return ChunkConfig(
        name="cs800_co100",
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " "],
    )


def _embedding_config(dim: int = _DIM) -> EmbeddingConfig:
    return EmbeddingConfig(
        name="bge-base",
        model_id="BAAI/bge-base-en-v1.5",
        dimensions=dim,
        query_instruction="Represent this question for searching relevant passages: ",
        passage_instruction="Represent this passage for retrieval: ",
        normalize=True,
        batch_size=32,
    )


def _mock_model(n: int, dim: int = _DIM) -> MagicMock:
    """Return a SentenceTransformer mock whose encode() returns a fixed array."""
    vectors = _RNG.random((n, dim), dtype=np.float32)
    mock = MagicMock()
    mock.encode.return_value = vectors
    return mock


class TestEmbedChunks:
    def test_output_jsonl_created(self, tmp_path: Path) -> None:
        chunks_path = _write_chunks(tmp_path)
        with patch(
            "sentence_transformers.SentenceTransformer", return_value=_mock_model(5)
        ):
            out = embed_chunks(
                chunks_path,
                _company(),
                _chunk_config(),
                _embedding_config(),
                tmp_path / "embeddings",
            )
        assert out.exists()
        assert out.suffix == ".jsonl"

    def test_output_record_count_matches_input(self, tmp_path: Path) -> None:
        chunks_path = _write_chunks(tmp_path, n=7)
        with patch(
            "sentence_transformers.SentenceTransformer", return_value=_mock_model(7)
        ):
            out = embed_chunks(
                chunks_path,
                _company(),
                _chunk_config(),
                _embedding_config(),
                tmp_path / "embeddings",
            )
        records = [
            json.loads(line) for line in out.read_text().splitlines() if line.strip()
        ]
        assert len(records) == 7

    def test_all_records_have_required_fields(self, tmp_path: Path) -> None:
        chunks_path = _write_chunks(tmp_path)
        with patch(
            "sentence_transformers.SentenceTransformer", return_value=_mock_model(5)
        ):
            out = embed_chunks(
                chunks_path,
                _company(),
                _chunk_config(),
                _embedding_config(),
                tmp_path / "embeddings",
            )
        for record in (
            json.loads(line) for line in out.read_text().splitlines() if line.strip()
        ):
            missing = _REQUIRED_EMBEDDING_FIELDS - set(record.keys())
            assert not missing, f"Record missing fields: {missing}"

    def test_embedding_dimension_matches_config(self, tmp_path: Path) -> None:
        chunks_path = _write_chunks(tmp_path)
        with patch(
            "sentence_transformers.SentenceTransformer", return_value=_mock_model(5)
        ):
            out = embed_chunks(
                chunks_path,
                _company(),
                _chunk_config(),
                _embedding_config(),
                tmp_path / "embeddings",
            )
        for record in (
            json.loads(line) for line in out.read_text().splitlines() if line.strip()
        ):
            assert len(record["embedding"]) == _DIM

    def test_embed_chunks_is_idempotent(self, tmp_path: Path) -> None:
        chunks_path = _write_chunks(tmp_path)
        embeddings_root = tmp_path / "embeddings"
        with patch(
            "sentence_transformers.SentenceTransformer", return_value=_mock_model(5)
        ):
            out1 = embed_chunks(
                chunks_path,
                _company(),
                _chunk_config(),
                _embedding_config(),
                embeddings_root,
            )
        mtime1 = out1.stat().st_mtime_ns
        # Second call must not reload the model or rewrite the file
        out2 = embed_chunks(
            chunks_path,
            _company(),
            _chunk_config(),
            _embedding_config(),
            embeddings_root,
        )
        assert out1 == out2
        assert out2.stat().st_mtime_ns == mtime1

    def test_passage_instruction_prepended_to_text(self, tmp_path: Path) -> None:
        chunks_path = _write_chunks(tmp_path, n=2)
        mock = _mock_model(2)
        with patch("sentence_transformers.SentenceTransformer", return_value=mock):
            embed_chunks(
                chunks_path,
                _company(),
                _chunk_config(),
                _embedding_config(),
                tmp_path / "embeddings",
            )
        call_args = mock.encode.call_args
        texts_passed: list[str] = call_args[0][0]
        instruction = "Represent this passage for retrieval: "
        for t in texts_passed:
            assert t.startswith(instruction), f"Instruction prefix missing: {t[:60]!r}"


class TestValidateEmbeddings:
    def _valid_record(self, chunk_id: str = "TEST_10-K_FY2023_0_0") -> dict[str, Any]:
        embedding = _RNG.random(_DIM, dtype=np.float32).tolist()
        return {
            "chunk_id": chunk_id,
            "ticker": "TEST",
            "cik": "0000000001",
            "company_name": "Test Company Inc.",
            "form_type": "10-K",
            "fiscal_year": "FY2023",
            "accession_number": "0000000001-23-000001",
            "block_index": 0,
            "section_label": "Item 1. Business",
            "item_number": "1",
            "item_suffix": None,
            "chunk_index": 0,
            "text": "Valid chunk text.",
            "char_count": 16,
            "chunked_at": "2026-05-30T00:00:00+00:00",
            "embedding": embedding,
            "embedded_at": "2026-05-30T01:00:00+00:00",
        }

    def test_valid_embeddings_pass(self, tmp_path: Path) -> None:
        path = tmp_path / "embeddings.jsonl"
        path.write_text(json.dumps(self._valid_record()) + "\n")
        assert validate_embeddings(path, expected_dim=_DIM) is True

    def test_all_zero_embedding_fails(self, tmp_path: Path) -> None:
        record = self._valid_record()
        record["embedding"] = [0.0] * _DIM
        path = tmp_path / "embeddings.jsonl"
        path.write_text(json.dumps(record) + "\n")
        assert validate_embeddings(path, expected_dim=_DIM) is False

    def test_wrong_dimension_fails(self, tmp_path: Path) -> None:
        record = self._valid_record()
        record["embedding"] = [0.1] * 384
        path = tmp_path / "embeddings.jsonl"
        path.write_text(json.dumps(record) + "\n")
        assert validate_embeddings(path, expected_dim=_DIM) is False

    def test_expected_count_mismatch_fails(self, tmp_path: Path) -> None:
        path = tmp_path / "embeddings.jsonl"
        path.write_text(json.dumps(self._valid_record()) + "\n")
        assert validate_embeddings(path, expected_dim=_DIM, expected_count=5) is False

    def test_expected_count_match_passes(self, tmp_path: Path) -> None:
        path = tmp_path / "embeddings.jsonl"
        records = [self._valid_record(f"TEST_10-K_FY2023_0_{i}") for i in range(3)]
        path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
        assert validate_embeddings(path, expected_dim=_DIM, expected_count=3) is True

    def test_missing_file_fails(self, tmp_path: Path) -> None:
        assert (
            validate_embeddings(tmp_path / "nonexistent.jsonl", expected_dim=_DIM)
            is False
        )
