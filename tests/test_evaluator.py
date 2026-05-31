"""Tests for src/evaluation/evaluator.py."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from src.evaluation.evaluator import (
    EvalQuery,
    EvalReport,
    EvalResult,
    _coverage_recall_at_k,
    _first_relevant_rank,
    _precision_at_k,
    _reciprocal_rank,
    build_report,
    compare_stages,
    evaluate_reranking,
    evaluate_retrieval,
    load_queries,
)
from src.reranking.reranker import RerankedResult
from src.retrieval.retriever import RetrievalResult

# ── Fixtures ──────────────────────────────────────────────────────────────────


def _make_eval_query(
    query_id: str = "q001",
    question: str = "What are Apple's revenue risks?",
    relevant_items: list[str] | None = None,
) -> EvalQuery:
    return EvalQuery(
        query_id=query_id,
        question=question,
        ticker="AAPL",
        form_type="10-K",
        fiscal_year="FY2023",
        relevant_items=relevant_items if relevant_items is not None else ["1A"],
        relevant_chunk_ids=[],
        notes="test query",
    )


def _make_retrieval_result(
    chunk_id: str, item_number: str, rank: int
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        text="sample text",
        score=0.8,
        rank=rank,
        ticker="AAPL",
        company_name="Apple Inc.",
        form_type="10-K",
        fiscal_year="FY2023",
        section_label=f"Item {item_number}",
        item_number=item_number,
        block_index=0,
        chunk_index=rank - 1,
    )


def _make_reranked_result(
    chunk_id: str, item_number: str, rerank_rank: int
) -> RerankedResult:
    return RerankedResult(
        chunk_id=chunk_id,
        text="sample text",
        retrieval_score=0.7,
        retrieval_rank=rerank_rank,
        ticker="AAPL",
        company_name="Apple Inc.",
        form_type="10-K",
        fiscal_year="FY2023",
        section_label=f"Item {item_number}",
        item_number=item_number,
        block_index=0,
        chunk_index=rerank_rank - 1,
        rerank_score=5.0,
        rerank_rank=rerank_rank,
    )


def _make_eval_result(
    query_id: str = "q001",
    recall: float = 1.0,
    precision: float = 0.8,
    rr: float = 1.0,
    first_rank: int | None = 1,
    hit: bool = True,
    stage: str = "retrieval",
    k: int = 20,
) -> EvalResult:
    return EvalResult(
        query_id=query_id,
        question="test",
        stage=stage,
        k=k,
        retrieved_ids=["id1"],
        retrieved_items=["1A"],
        relevant_items=["1A"],
        recall_at_k=recall,
        precision_at_k=precision,
        reciprocal_rank=rr,
        first_relevant_rank=first_rank,
        hit=hit,
    )


def _make_report(
    stage: str = "retrieval",
    k: int = 20,
    mrr: float = 0.75,
    recall: float = 0.80,
    precision: float = 0.50,
    hit_rate: float = 1.0,
    n: int = 5,
) -> EvalReport:
    return EvalReport(
        stage=stage,
        k=k,
        n_queries=n,
        mean_recall_at_k=recall,
        mean_precision_at_k=precision,
        mrr=mrr,
        hit_rate=hit_rate,
        per_query=[],
    )


# ── TestCoverageRecallAtK ─────────────────────────────────────────────────────


class TestCoverageRecallAtK:
    def test_all_sections_covered_returns_1(self) -> None:
        retrieved = ["1A", "1A", "1A", "8", "7"]
        assert _coverage_recall_at_k(retrieved, ["1A", "8"], k=5) == 1.0

    def test_no_relevant_section_in_results_returns_0(self) -> None:
        retrieved = ["1", "1", "7", "8", "8"]
        assert _coverage_recall_at_k(retrieved, ["1A"], k=5) == 0.0

    def test_partial_coverage_returns_correct_fraction(self) -> None:
        # relevant_items = ["1A", "7A", "8"] — only 1A and 8 covered in top-5
        retrieved = ["1A", "1A", "1", "8", "1"]
        result = _coverage_recall_at_k(retrieved, ["1A", "7A", "8"], k=5)
        assert abs(result - 2 / 3) < 1e-9

    def test_empty_relevant_items_returns_0(self) -> None:
        retrieved = ["1A", "1A", "8"]
        assert _coverage_recall_at_k(retrieved, [], k=5) == 0.0

    def test_k_larger_than_retrieved_uses_all_results(self) -> None:
        retrieved = ["1A", "8"]
        assert _coverage_recall_at_k(retrieved, ["1A", "8"], k=50) == 1.0

    def test_case_insensitive_matching(self) -> None:
        retrieved = ["1a", "8"]
        assert _coverage_recall_at_k(retrieved, ["1A", "8"], k=5) == 1.0


# ── TestPrecisionAtK ──────────────────────────────────────────────────────────


class TestPrecisionAtK:
    def test_all_chunks_relevant_returns_1(self) -> None:
        retrieved = ["1A", "1A", "1A", "1A", "1A"]
        assert _precision_at_k(retrieved, ["1A"], k=5) == 1.0

    def test_no_chunks_relevant_returns_0(self) -> None:
        retrieved = ["1", "7", "8", "1", "7"]
        assert _precision_at_k(retrieved, ["1A"], k=5) == 0.0

    def test_mixed_returns_correct_fraction(self) -> None:
        # 3 of 5 chunks from relevant section
        retrieved = ["1A", "1", "1A", "8", "1A"]
        assert _precision_at_k(retrieved, ["1A"], k=5) == 3 / 5

    def test_k_zero_returns_0(self) -> None:
        retrieved = ["1A", "1A"]
        assert _precision_at_k(retrieved, ["1A"], k=0) == 0.0

    def test_multiple_relevant_items_counted(self) -> None:
        # relevant: 1A and 8; top-4: 1A, 8, 1A, 7
        retrieved = ["1A", "8", "1A", "7", "1"]
        result = _precision_at_k(retrieved, ["1A", "8"], k=4)
        assert result == 3 / 4


# ── TestReciprocalRank ────────────────────────────────────────────────────────


class TestReciprocalRank:
    def test_first_result_relevant_returns_1(self) -> None:
        retrieved = ["1A", "1", "8", "7", "7A"]
        assert _reciprocal_rank(retrieved, ["1A"]) == 1.0

    def test_second_result_relevant_returns_half(self) -> None:
        retrieved = ["1", "1A", "8", "7", "7A"]
        assert _reciprocal_rank(retrieved, ["1A"]) == 0.5

    def test_fifth_result_relevant_returns_point2(self) -> None:
        retrieved = ["1", "7", "8", "7A", "1A"]
        assert abs(_reciprocal_rank(retrieved, ["1A"]) - 0.2) < 1e-9

    def test_no_relevant_result_returns_0(self) -> None:
        retrieved = ["1", "7", "8", "7A", "2"]
        assert _reciprocal_rank(retrieved, ["1A"]) == 0.0


# ── TestFirstRelevantRank ─────────────────────────────────────────────────────


class TestFirstRelevantRank:
    def test_returns_correct_rank_when_found(self) -> None:
        retrieved = ["1", "7", "1A", "8"]
        assert _first_relevant_rank(retrieved, ["1A"]) == 3

    def test_returns_none_when_not_found(self) -> None:
        retrieved = ["1", "7", "8"]
        assert _first_relevant_rank(retrieved, ["1A"]) is None

    def test_rank_1_when_first_result_relevant(self) -> None:
        retrieved = ["1A", "1", "7"]
        assert _first_relevant_rank(retrieved, ["1A"]) == 1


# ── TestBuildReport ───────────────────────────────────────────────────────────


class TestBuildReport:
    def test_empty_results_returns_zero_report(self) -> None:
        report = build_report([], stage="retrieval", k=20)
        assert report["n_queries"] == 0
        assert report["mrr"] == 0.0
        assert report["mean_recall_at_k"] == 0.0
        assert report["mean_precision_at_k"] == 0.0
        assert report["hit_rate"] == 0.0

    def test_mrr_equals_mean_of_reciprocal_ranks(self) -> None:
        results = [
            _make_eval_result("q1", rr=1.0),
            _make_eval_result("q2", rr=0.5),
            _make_eval_result("q3", rr=0.25),
        ]
        report = build_report(results, stage="retrieval", k=20)
        assert abs(report["mrr"] - (1.0 + 0.5 + 0.25) / 3) < 1e-9

    def test_hit_rate_computed_correctly(self) -> None:
        results = [
            _make_eval_result("q1", hit=True),
            _make_eval_result("q2", hit=False),
            _make_eval_result("q3", hit=True),
            _make_eval_result("q4", hit=True),
        ]
        report = build_report(results, stage="retrieval", k=20)
        assert abs(report["hit_rate"] - 3 / 4) < 1e-9

    def test_stage_and_k_preserved(self) -> None:
        report = build_report([_make_eval_result()], stage="reranking", k=5)
        assert report["stage"] == "reranking"
        assert report["k"] == 5

    def test_per_query_list_preserved(self) -> None:
        results = [_make_eval_result("q1"), _make_eval_result("q2")]
        report = build_report(results, stage="retrieval", k=20)
        assert len(report["per_query"]) == 2


# ── TestCompareStages ─────────────────────────────────────────────────────────


class TestCompareStages:
    def test_mrr_delta_computed_correctly(self) -> None:
        retrieval = _make_report(stage="retrieval", k=20, mrr=0.50)
        reranking = _make_report(stage="reranking", k=5, mrr=0.75)
        comparison = compare_stages(retrieval, reranking)
        assert abs(comparison["mrr_delta"] - 0.25) < 1e-9

    def test_precision_delta_computed_correctly(self) -> None:
        retrieval = _make_report(precision=0.30)
        reranking = _make_report(precision=0.80)
        comparison = compare_stages(retrieval, reranking)
        assert abs(comparison["precision_delta"] - 0.50) < 1e-9

    def test_report_contains_both_stages(self) -> None:
        retrieval = _make_report(stage="retrieval", k=20)
        reranking = _make_report(stage="reranking", k=5)
        comparison = compare_stages(retrieval, reranking)
        assert comparison["retrieval"]["stage"] == "retrieval"
        assert comparison["reranking"]["stage"] == "reranking"

    def test_recall_note_references_both_k_values(self) -> None:
        retrieval = _make_report(stage="retrieval", k=20)
        reranking = _make_report(stage="reranking", k=5)
        comparison = compare_stages(retrieval, reranking)
        assert "20" in comparison["recall_note"]
        assert "5" in comparison["recall_note"]


# ── TestLoadQueries ───────────────────────────────────────────────────────────


class TestLoadQueries:
    def test_valid_queries_load_correctly(self) -> None:
        queries_data = [
            {
                "query_id": "q001",
                "question": "What are Apple's risks?",
                "ticker": "AAPL",
                "form_type": "10-K",
                "fiscal_year": "FY2023",
                "relevant_items": ["1A"],
                "relevant_chunk_ids": [],
                "notes": "test",
            }
        ]
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, encoding="utf-8"
        ) as f:
            json.dump(queries_data, f)
            tmp_path = Path(f.name)
        try:
            queries = load_queries(tmp_path)
            assert len(queries) == 1
            assert queries[0]["query_id"] == "q001"
            assert queries[0]["relevant_items"] == ["1A"]
        finally:
            tmp_path.unlink()

    def test_missing_field_raises_value_error(self) -> None:
        queries_data = [{"query_id": "q001", "question": "test"}]
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, encoding="utf-8"
        ) as f:
            json.dump(queries_data, f)
            tmp_path = Path(f.name)
        try:
            with pytest.raises(ValueError, match="missing fields"):
                load_queries(tmp_path)
        finally:
            tmp_path.unlink()

    def test_empty_list_returns_empty(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, encoding="utf-8"
        ) as f:
            json.dump([], f)
            tmp_path = Path(f.name)
        try:
            queries = load_queries(tmp_path)
            assert queries == []
        finally:
            tmp_path.unlink()

    def test_non_array_raises_value_error(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, encoding="utf-8"
        ) as f:
            json.dump({"query_id": "q001"}, f)
            tmp_path = Path(f.name)
        try:
            with pytest.raises(ValueError, match="JSON array"):
                load_queries(tmp_path)
        finally:
            tmp_path.unlink()


# ── TestEvaluateRetrieval ─────────────────────────────────────────────────────


class TestEvaluateRetrieval:
    def test_result_count_matches_query_count(self) -> None:
        queries = [_make_eval_query("q001"), _make_eval_query("q002")]

        def mock_retriever(question: str) -> list[RetrievalResult]:
            return [_make_retrieval_result(f"chunk_{i}", "1A", i + 1) for i in range(5)]

        report = evaluate_retrieval(queries, mock_retriever, k=5)
        assert report["n_queries"] == 2
        assert len(report["per_query"]) == 2

    def test_perfect_retrieval_produces_perfect_metrics(self) -> None:
        queries = [_make_eval_query("q001", relevant_items=["1A"])]

        def mock_retriever(question: str) -> list[RetrievalResult]:
            return [_make_retrieval_result(f"chunk_{i}", "1A", i + 1) for i in range(5)]

        report = evaluate_retrieval(queries, mock_retriever, k=5)
        assert report["mrr"] == 1.0
        assert report["mean_precision_at_k"] == 1.0
        assert report["hit_rate"] == 1.0


# ── TestEvaluateReranking ─────────────────────────────────────────────────────


class TestEvaluateReranking:
    def test_result_count_matches_query_count(self) -> None:
        queries = [_make_eval_query("q001"), _make_eval_query("q002")]

        def mock_retriever(question: str) -> list[RetrievalResult]:
            return [_make_retrieval_result(f"chunk_{i}", "1A", i + 1) for i in range(5)]

        def mock_reranker(
            question: str, candidates: list[RetrievalResult]
        ) -> list[RerankedResult]:
            return [
                _make_reranked_result(c["chunk_id"], c["item_number"], i + 1)
                for i, c in enumerate(candidates[:3])
            ]

        report = evaluate_reranking(
            queries, mock_retriever, mock_reranker, reranking_k=3
        )
        assert report["n_queries"] == 2
        assert report["k"] == 3

    def test_stage_label_is_reranking(self) -> None:
        queries = [_make_eval_query()]

        def mock_retriever(question: str) -> list[RetrievalResult]:
            return [_make_retrieval_result("c1", "1A", 1)]

        def mock_reranker(
            question: str, candidates: list[RetrievalResult]
        ) -> list[RerankedResult]:
            return [_make_reranked_result("c1", "1A", 1)]

        report = evaluate_reranking(queries, mock_retriever, mock_reranker)
        assert report["stage"] == "reranking"
