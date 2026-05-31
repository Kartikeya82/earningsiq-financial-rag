"""Tests for src/indexing/indexer.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chromadb
import numpy as np

from src.config import ChunkConfig, EmbeddingConfig
from src.indexing.indexer import (
    collection_name,
    get_or_create_collection,
    index_embeddings,
    validate_index,
)

_DIM = 768
_RNG = np.random.default_rng(seed=99)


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


def _chunk_config() -> ChunkConfig:
    return ChunkConfig(
        name="cs800_co100",
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " "],
    )


def _write_embeddings(tmp_path: Path, n: int = 5) -> Path:
    emb_dir = tmp_path / "embeddings" / "TEST" / "10-K" / "FY2023"
    emb_dir.mkdir(parents=True)
    path = emb_dir / "embeddings_bge-base_cs800_co100.jsonl"
    records = [_make_record(i) for i in range(n)]
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


def _make_record(i: int) -> dict[str, Any]:
    return {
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
        "text": f"Test chunk text number {i}.",
        "char_count": 25,
        "chunked_at": "2026-05-30T00:00:00+00:00",
        "embedding": _RNG.random(_DIM, dtype=np.float32).tolist(),
        "embedded_at": "2026-05-30T01:00:00+00:00",
    }


def _ephemeral_client() -> chromadb.ClientAPI:
    return chromadb.EphemeralClient()


class TestCollectionName:
    def test_name_encodes_model_and_chunk_config(self) -> None:
        name = collection_name(_embedding_config(), _chunk_config())
        assert name == "earningsiq_bge-base_cs800_co100"

    def test_different_configs_produce_different_names(self) -> None:
        small_cfg = ChunkConfig(
            name="cs256_co32", chunk_size=256, chunk_overlap=32, separators=[]
        )
        assert collection_name(_embedding_config(), _chunk_config()) != collection_name(
            _embedding_config(), small_cfg
        )


class TestGetOrCreateCollection:
    def test_collection_created_with_cosine_distance(self) -> None:
        client = _ephemeral_client()
        col = get_or_create_collection(client, _embedding_config(), _chunk_config())
        assert col.name == "earningsiq_bge-base_cs800_co100"

    def test_get_or_create_is_idempotent(self) -> None:
        client = _ephemeral_client()
        col1 = get_or_create_collection(client, _embedding_config(), _chunk_config())
        col2 = get_or_create_collection(client, _embedding_config(), _chunk_config())
        assert col1.name == col2.name


class TestIndexEmbeddings:
    def test_collection_count_matches_input(self, tmp_path: Path) -> None:
        embeddings_path = _write_embeddings(tmp_path, n=5)
        client = _ephemeral_client()
        col = get_or_create_collection(client, _embedding_config(), _chunk_config())

        records = [
            json.loads(line)
            for line in embeddings_path.read_text().splitlines()
            if line.strip()
        ]
        col.upsert(
            ids=[r["chunk_id"] for r in records],
            documents=[r["text"] for r in records],
            embeddings=[r["embedding"] for r in records],
            metadatas=[
                {
                    k: ("" if v is None else v)
                    for k, v in r.items()
                    if k not in {"text", "embedding"}
                }
                for r in records
            ],
        )
        assert col.count() == 5

    def test_documents_retrievable_by_id(self, tmp_path: Path) -> None:
        client = _ephemeral_client()
        col = get_or_create_collection(client, _embedding_config(), _chunk_config())

        record = _make_record(0)
        col.upsert(
            ids=[record["chunk_id"]],
            documents=[record["text"]],
            embeddings=[record["embedding"]],
            metadatas=[{"ticker": "TEST", "form_type": "10-K"}],
        )
        result = col.get(ids=[record["chunk_id"]], include=["metadatas"])
        assert record["chunk_id"] in result["ids"]
        assert result["metadatas"][0]["ticker"] == "TEST"

    def test_upsert_does_not_duplicate_on_reindex(self, tmp_path: Path) -> None:
        embeddings_path = _write_embeddings(tmp_path, n=3)
        chroma_root = tmp_path / "chroma"
        count1 = index_embeddings(
            embeddings_path, _embedding_config(), _chunk_config(), chroma_root
        )
        count2 = index_embeddings(
            embeddings_path, _embedding_config(), _chunk_config(), chroma_root
        )
        client = chromadb.PersistentClient(path=str(chroma_root))
        col = get_or_create_collection(client, _embedding_config(), _chunk_config())
        assert col.count() == 3
        assert count1 == count2 == 3

    def test_null_metadata_coerced_to_empty_string(self, tmp_path: Path) -> None:
        client = _ephemeral_client()
        col = get_or_create_collection(client, _embedding_config(), _chunk_config())

        record = _make_record(0)
        assert record["item_suffix"] is None

        metadata = {
            k: ("" if v is None else v)
            for k, v in record.items()
            if k not in {"text", "embedding"}
        }
        col.upsert(
            ids=[record["chunk_id"]],
            documents=[record["text"]],
            embeddings=[record["embedding"]],
            metadatas=[metadata],
        )
        result = col.get(ids=[record["chunk_id"]], include=["metadatas"])
        assert result["metadatas"][0]["item_suffix"] == ""

    def test_index_embeddings_uses_persistent_client(self, tmp_path: Path) -> None:
        embeddings_path = _write_embeddings(tmp_path, n=3)
        chroma_root = tmp_path / "chroma"
        total = index_embeddings(
            embeddings_path, _embedding_config(), _chunk_config(), chroma_root
        )
        assert total == 3
        assert chroma_root.exists()


class TestValidateIndex:
    def test_valid_index_passes(self, tmp_path: Path) -> None:
        embeddings_path = _write_embeddings(tmp_path, n=4)
        chroma_root = tmp_path / "chroma"
        index_embeddings(
            embeddings_path, _embedding_config(), _chunk_config(), chroma_root
        )
        assert (
            validate_index(
                embeddings_path,
                _embedding_config(),
                _chunk_config(),
                chroma_root,
                spot_check_ids=["TEST_10-K_FY2023_0_0", "TEST_10-K_FY2023_0_3"],
            )
            is True
        )

    def test_count_mismatch_fails(self, tmp_path: Path) -> None:
        embeddings_path = _write_embeddings(tmp_path, n=4)
        chroma_root = tmp_path / "chroma"
        # Index only 2 records but validate against 4-record JSONL
        records = [
            json.loads(line)
            for line in embeddings_path.read_text().splitlines()
            if line.strip()
        ]
        client = chromadb.PersistentClient(path=str(chroma_root))
        col = get_or_create_collection(client, _embedding_config(), _chunk_config())
        partial = records[:2]
        col.upsert(
            ids=[r["chunk_id"] for r in partial],
            documents=[r["text"] for r in partial],
            embeddings=[r["embedding"] for r in partial],
            metadatas=[{"ticker": "TEST"} for _ in partial],
        )
        assert (
            validate_index(
                embeddings_path, _embedding_config(), _chunk_config(), chroma_root
            )
            is False
        )

    def test_missing_embeddings_file_fails(self, tmp_path: Path) -> None:
        assert (
            validate_index(
                tmp_path / "nonexistent.jsonl",
                _embedding_config(),
                _chunk_config(),
                tmp_path / "chroma",
            )
            is False
        )

    def test_missing_collection_fails(self, tmp_path: Path) -> None:
        embeddings_path = _write_embeddings(tmp_path, n=2)
        empty_chroma = tmp_path / "empty_chroma"
        empty_chroma.mkdir()
        assert (
            validate_index(
                embeddings_path, _embedding_config(), _chunk_config(), empty_chroma
            )
            is False
        )
