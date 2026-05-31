"""Tests for src/retrieval/retriever.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np

from src.config import ChunkConfig, CompanyConfig, EmbeddingConfig
from src.retrieval.retriever import RetrievalResult, retrieve_chunks, validate_retriever

_DIM = 768
_RNG = np.random.default_rng(seed=77)


def _embedding_config() -> EmbeddingConfig:
    return EmbeddingConfig(
        name="bge-base",
        model_id="BAAI/bge-base-en-v1.5",
        dimensions=_DIM,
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


def _company() -> CompanyConfig:
    return CompanyConfig(
        ticker="AAPL",
        cik="0000320193",
        name="Apple Inc.",
        enabled=True,
        filings=[],
    )


def _make_query_result(n: int) -> dict[str, Any]:
    """Build a ChromaDB collection.query() result dict with n results."""
    return {
        "ids": [[f"AAPL_10-K_FY2023_0_{i}" for i in range(n)]],
        "documents": [[f"Risk factor text number {i}." for i in range(n)]],
        "distances": [[(i + 1) * 0.1 for i in range(n)]],
        "metadatas": [
            [
                {
                    "chunk_id": f"AAPL_10-K_FY2023_0_{i}",
                    "ticker": "AAPL",
                    "company_name": "Apple Inc.",
                    "form_type": "10-K",
                    "fiscal_year": "FY2023",
                    "section_label": "Item 1A. Risk Factors",
                    "item_number": "1A",
                    "item_suffix": "A",
                    "block_index": 1,
                    "chunk_index": i,
                    "char_count": 100,
                    "chunked_at": "2026-05-30T00:00:00+00:00",
                    "embedded_at": "2026-05-30T01:00:00+00:00",
                }
                for i in range(n)
            ]
        ],
    }


def _mock_collection(query_result: dict[str, Any], count: int = 5) -> MagicMock:
    col = MagicMock()
    col.count.return_value = count
    col.query.return_value = query_result
    return col


def _mock_chromadb_client(collection: MagicMock) -> MagicMock:
    client = MagicMock()
    client.get_collection.return_value = collection
    col_info = MagicMock()
    col_info.name = "earningsiq_bge-base_cs800_co100"
    client.list_collections.return_value = [col_info]
    return client


def _mock_model() -> MagicMock:
    model = MagicMock()
    model.encode.return_value = _RNG.random((1, _DIM), dtype=np.float32)
    return model


class TestRetrieveChunks:
    def _call(
        self,
        tmp_path: Path,
        count: int = 5,
        top_k: int = 5,
        form_type: str | None = None,
        fiscal_year: str | None = None,
    ) -> list[RetrievalResult]:
        col = _mock_collection(_make_query_result(count), count=count)
        client = _mock_chromadb_client(col)
        model = _mock_model()
        with patch(
            "src.retrieval.retriever.chromadb.PersistentClient", return_value=client
        ):
            with patch("sentence_transformers.SentenceTransformer", return_value=model):
                return retrieve_chunks(
                    "test query",
                    _company(),
                    _embedding_config(),
                    _chunk_config(),
                    tmp_path / "chroma",
                    top_k=top_k,
                    form_type=form_type,
                    fiscal_year=fiscal_year,
                )

    def test_returns_top_k_results(self, tmp_path: Path) -> None:
        results = self._call(tmp_path, count=5, top_k=5)
        assert len(results) == 5

    def test_results_sorted_by_score_descending(self, tmp_path: Path) -> None:
        results = self._call(tmp_path, count=3, top_k=3)
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_rank_starts_at_one_and_is_sequential(self, tmp_path: Path) -> None:
        results = self._call(tmp_path, count=4, top_k=4)
        assert [r["rank"] for r in results] == list(range(1, 5))

    def test_ticker_filter_always_applied(self, tmp_path: Path) -> None:
        col = _mock_collection(_make_query_result(3), count=3)
        client = _mock_chromadb_client(col)
        model = _mock_model()
        with patch(
            "src.retrieval.retriever.chromadb.PersistentClient", return_value=client
        ):
            with patch("sentence_transformers.SentenceTransformer", return_value=model):
                retrieve_chunks(
                    "test query",
                    _company(),
                    _embedding_config(),
                    _chunk_config(),
                    tmp_path / "chroma",
                )
        where = col.query.call_args.kwargs["where"]
        assert "ticker" in str(where)

    def test_form_type_filter_optional(self, tmp_path: Path) -> None:
        col = _mock_collection(_make_query_result(2), count=2)
        client = _mock_chromadb_client(col)
        model = _mock_model()
        with patch(
            "src.retrieval.retriever.chromadb.PersistentClient", return_value=client
        ):
            with patch("sentence_transformers.SentenceTransformer", return_value=model):
                retrieve_chunks(
                    "test query",
                    _company(),
                    _embedding_config(),
                    _chunk_config(),
                    tmp_path / "chroma",
                    form_type=None,
                )
        where = col.query.call_args.kwargs["where"]
        assert "form_type" not in str(where)

    def test_fiscal_year_filter_optional(self, tmp_path: Path) -> None:
        col = _mock_collection(_make_query_result(2), count=2)
        client = _mock_chromadb_client(col)
        model = _mock_model()
        with patch(
            "src.retrieval.retriever.chromadb.PersistentClient", return_value=client
        ):
            with patch("sentence_transformers.SentenceTransformer", return_value=model):
                retrieve_chunks(
                    "test query",
                    _company(),
                    _embedding_config(),
                    _chunk_config(),
                    tmp_path / "chroma",
                    fiscal_year=None,
                )
        where = col.query.call_args.kwargs["where"]
        assert "fiscal_year" not in str(where)

    def test_and_clause_when_multiple_filters(self, tmp_path: Path) -> None:
        col = _mock_collection(_make_query_result(2), count=2)
        client = _mock_chromadb_client(col)
        model = _mock_model()
        with patch(
            "src.retrieval.retriever.chromadb.PersistentClient", return_value=client
        ):
            with patch("sentence_transformers.SentenceTransformer", return_value=model):
                retrieve_chunks(
                    "test query",
                    _company(),
                    _embedding_config(),
                    _chunk_config(),
                    tmp_path / "chroma",
                    form_type="10-K",
                    fiscal_year="FY2023",
                )
        where = col.query.call_args.kwargs["where"]
        assert "$and" in where
        assert len(where["$and"]) == 3

    def test_query_instruction_prepended(self, tmp_path: Path) -> None:
        col = _mock_collection(_make_query_result(2), count=2)
        client = _mock_chromadb_client(col)
        model = _mock_model()
        with patch(
            "src.retrieval.retriever.chromadb.PersistentClient", return_value=client
        ):
            with patch("sentence_transformers.SentenceTransformer", return_value=model):
                retrieve_chunks(
                    "What are the risk factors?",
                    _company(),
                    _embedding_config(),
                    _chunk_config(),
                    tmp_path / "chroma",
                )
        texts_passed: list[str] = model.encode.call_args.args[0]
        instruction = "Represent this question for searching relevant passages: "
        assert texts_passed[0].startswith(instruction)

    def test_empty_collection_returns_empty_list(self, tmp_path: Path) -> None:
        results = self._call(tmp_path, count=0, top_k=5)
        assert results == []

    def test_result_schema_has_all_required_fields(self, tmp_path: Path) -> None:
        results = self._call(tmp_path, count=1, top_k=1)
        assert len(results) == 1
        required = {
            "chunk_id",
            "text",
            "score",
            "rank",
            "ticker",
            "company_name",
            "form_type",
            "fiscal_year",
            "section_label",
            "item_number",
            "block_index",
            "chunk_index",
        }
        missing = required - set(results[0].keys())
        assert not missing, f"RetrievalResult missing fields: {missing}"


class TestValidateRetriever:
    def test_valid_collection_passes(self, tmp_path: Path) -> None:
        col = _mock_collection(_make_query_result(5), count=5)
        client = _mock_chromadb_client(col)
        model = _mock_model()
        with patch(
            "src.retrieval.retriever.chromadb.PersistentClient", return_value=client
        ):
            with patch("sentence_transformers.SentenceTransformer", return_value=model):
                assert (
                    validate_retriever(
                        _embedding_config(), _chunk_config(), tmp_path / "chroma"
                    )
                    is True
                )

    def test_empty_collection_fails(self, tmp_path: Path) -> None:
        col = _mock_collection(_make_query_result(0), count=0)
        client = _mock_chromadb_client(col)
        with patch(
            "src.retrieval.retriever.chromadb.PersistentClient", return_value=client
        ):
            assert (
                validate_retriever(
                    _embedding_config(), _chunk_config(), tmp_path / "chroma"
                )
                is False
            )

    def test_missing_collection_fails(self, tmp_path: Path) -> None:
        client = MagicMock()
        client.list_collections.return_value = []
        with patch(
            "src.retrieval.retriever.chromadb.PersistentClient", return_value=client
        ):
            assert (
                validate_retriever(
                    _embedding_config(), _chunk_config(), tmp_path / "chroma"
                )
                is False
            )
