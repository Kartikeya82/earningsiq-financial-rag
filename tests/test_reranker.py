"""Tests for src/reranking/reranker.py."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np

from src.reranking.reranker import rerank_results, validate_reranker
from src.retrieval.retriever import RetrievalResult


def _make_retrieval_results(n: int) -> list[RetrievalResult]:
    """Build n RetrievalResult dicts with descending cosine scores."""
    return [
        RetrievalResult(
            chunk_id=f"AAPL_10-K_FY2023_0_{i}",
            text=f"Risk factor text number {i}.",
            score=round(0.9 - i * 0.05, 4),
            rank=i + 1,
            ticker="AAPL",
            company_name="Apple Inc.",
            form_type="10-K",
            fiscal_year="FY2023",
            section_label="Item 1A. Risk Factors",
            item_number="1A",
            block_index=1,
            chunk_index=i,
        )
        for i in range(n)
    ]


def _mock_model(scores: list[float]) -> MagicMock:
    model = MagicMock()
    model.predict.return_value = np.array(scores)
    return model


class TestRerankResults:
    def test_returns_top_n_results(self) -> None:
        candidates = _make_retrieval_results(5)
        model = _mock_model([0.5, 0.9, 0.3, 0.8, 0.1])
        with patch("sentence_transformers.CrossEncoder", return_value=model):
            results = rerank_results("test query", candidates, top_n=3)
        assert len(results) == 3

    def test_sorted_by_rerank_score_descending(self) -> None:
        candidates = _make_retrieval_results(5)
        model = _mock_model([0.1, 0.9, 0.5, 0.8, 0.3])
        with patch("sentence_transformers.CrossEncoder", return_value=model):
            results = rerank_results("test query", candidates, top_n=5)
        scores = [r["rerank_score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_rerank_rank_starts_at_one_and_is_sequential(self) -> None:
        candidates = _make_retrieval_results(4)
        model = _mock_model([0.2, 0.8, 0.5, 0.9])
        with patch("sentence_transformers.CrossEncoder", return_value=model):
            results = rerank_results("test query", candidates, top_n=4)
        assert [r["rerank_rank"] for r in results] == list(range(1, 5))

    def test_retrieval_score_preserved(self) -> None:
        candidates = _make_retrieval_results(3)
        original_scores = {r["chunk_id"]: r["score"] for r in candidates}
        model = _mock_model([0.9, 0.3, 0.6])
        with patch("sentence_transformers.CrossEncoder", return_value=model):
            results = rerank_results("test query", candidates, top_n=3)
        for r in results:
            assert r["retrieval_score"] == original_scores[r["chunk_id"]]

    def test_retrieval_rank_preserved(self) -> None:
        candidates = _make_retrieval_results(3)
        original_ranks = {r["chunk_id"]: r["rank"] for r in candidates}
        model = _mock_model([0.9, 0.3, 0.6])
        with patch("sentence_transformers.CrossEncoder", return_value=model):
            results = rerank_results("test query", candidates, top_n=3)
        for r in results:
            assert r["retrieval_rank"] == original_ranks[r["chunk_id"]]

    def test_all_metadata_fields_preserved(self) -> None:
        candidates = _make_retrieval_results(1)
        model = _mock_model([4.2])
        with patch("sentence_transformers.CrossEncoder", return_value=model):
            results = rerank_results("test query", candidates, top_n=1)
        assert len(results) == 1
        r = results[0]
        required = {
            "chunk_id",
            "text",
            "retrieval_score",
            "retrieval_rank",
            "ticker",
            "company_name",
            "form_type",
            "fiscal_year",
            "section_label",
            "item_number",
            "block_index",
            "chunk_index",
            "rerank_score",
            "rerank_rank",
        }
        missing = required - set(r.keys())
        assert not missing, f"RerankedResult missing fields: {missing}"

    def test_empty_candidates_returns_empty_list(self) -> None:
        results = rerank_results("test query", [])
        assert results == []

    def test_cross_encoder_called_with_correct_pairs(self) -> None:
        candidates = _make_retrieval_results(3)
        model = _mock_model([0.5, 0.8, 0.3])
        with patch("sentence_transformers.CrossEncoder", return_value=model):
            rerank_results("What are the risk factors?", candidates)
        pairs_passed = model.predict.call_args.args[0]
        expected = [("What are the risk factors?", r["text"]) for r in candidates]
        assert pairs_passed == expected

    def test_top_n_greater_than_candidates_returns_all(self) -> None:
        candidates = _make_retrieval_results(3)
        model = _mock_model([0.5, 0.8, 0.3])
        with patch("sentence_transformers.CrossEncoder", return_value=model):
            results = rerank_results("test query", candidates, top_n=20)
        assert len(results) == 3

    def test_rerank_score_from_model_predict(self) -> None:
        candidates = _make_retrieval_results(3)
        predict_scores = [1.0, 3.0, 2.0]
        model = _mock_model(predict_scores)
        with patch("sentence_transformers.CrossEncoder", return_value=model):
            results = rerank_results("test query", candidates, top_n=3)
        result_scores = [r["rerank_score"] for r in results]
        assert result_scores == sorted(predict_scores, reverse=True)

    def test_ranking_order_differs_from_retrieval_order(self) -> None:
        candidates = _make_retrieval_results(5)
        # Retrieval order: ranks 1,2,3,4,5 by cosine (descending)
        # Cross-encoder reverses the order: last retrieved chunk scores highest
        predict_scores = [0.1, 0.2, 0.3, 0.4, 0.5]
        model = _mock_model(predict_scores)
        with patch("sentence_transformers.CrossEncoder", return_value=model):
            results = rerank_results("test query", candidates, top_n=5)
        # After reranking, candidate with retrieval_rank=5 should be rerank_rank=1
        top_result = results[0]
        assert top_result["retrieval_rank"] == 5
        assert top_result["rerank_rank"] == 1


class TestValidateReranker:
    def test_valid_model_passes(self) -> None:
        model = _mock_model([3.14])
        with patch("sentence_transformers.CrossEncoder", return_value=model):
            assert validate_reranker() is True

    def test_predict_failure_returns_false(self) -> None:
        model = MagicMock()
        model.predict.side_effect = RuntimeError("model inference error")
        with patch("sentence_transformers.CrossEncoder", return_value=model):
            assert validate_reranker() is False

    def test_load_failure_returns_false(self) -> None:
        with patch(
            "sentence_transformers.CrossEncoder",
            side_effect=OSError("model not found"),
        ):
            assert validate_reranker() is False
