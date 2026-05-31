"""Retrieval evaluation metrics for EarningsIQ.

## Learning: Evaluation Metrics for RAG Systems

### A. Coverage Recall@K
Measures whether retrieved top-K chunks cover all relevant sections.  For each
query, each relevant item (section) contributes 1 if at least one retrieved
top-K chunk comes from that section, 0 otherwise. Average is taken over relevant
items. Unlike standard Recall@K (fraction of all relevant chunks retrieved),
coverage recall is bounded by the number of distinct sections, not the total
chunk count. This makes it interpretable even when one section contains many
chunks — Item 1A has 85 chunks; a standard Recall@5 of 5/85 = 0.06 is
misleading. Coverage Recall@5 of 1.0 means every relevant section had at least
one representative chunk in the top-5.

### B. Precision@K
Measures retrieval noise: what fraction of the top-K chunks come from sections
that actually contain the answer? High precision means less irrelevant context
is passed to the LLM. At K=5 (reranking output), precision should be higher
than at K=20 (retrieval output) because the reranker discards noise chunks.
Example: top-5 contains 4 Item-1A chunks for a risk question → Precision@5 = 0.8.

### C. Mean Reciprocal Rank (MRR)
Measures how high the first relevant chunk appears. An MRR of 1.0 means the
first chunk is always from a relevant section. An MRR of 0.5 means the first
relevant chunk typically appears around rank 2. Reranking should increase MRR
by promoting high-relevance chunks toward rank 1, even when the bi-encoder
assigned them lower cosine similarity scores.

### D. Hit Rate@K
Binary per-query: did any chunk from a relevant section appear in the top-K?
Hit rate is the most forgiving metric. A system that always returns at least one
relevant chunk will score Hit Rate = 1.0 regardless of Recall or MRR. Useful as
a floor check: if Hit Rate@5 < 1.0, some queries fail completely.

### E. Why item-level ground truth?
Chunk-level ground truth (specifying exact chunk IDs) requires labelling every
individual chunk for each question — a significant annotation burden. Item-level
ground truth (specifying which sections contain the answer) is far cheaper to
produce and provides interpretable evaluation signal. A question about revenue
risks answered in Item 1A: any Item 1A chunk is at least partially relevant, so
section-level relevance is a valid proxy for Phase 1. Chunk-level annotations
can be added incrementally as `relevant_chunk_ids` in queries.json.

### F. Retrieval vs reranking comparison
Running both stages with the same query set gives a before-vs-after comparison.
Key insight: K values differ (K=20 for retrieval, K=5 for reranking), so raw
Recall values are not directly comparable — they will always be lower post-
rerank simply because fewer chunks are considered. MRR and Precision@K are
more stable for cross-stage comparison because they measure the quality of what
is selected, not just how much was selected.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import TypeAlias, TypedDict

from src.reranking.reranker import RerankedResult
from src.retrieval.retriever import RetrievalResult

logger = logging.getLogger(__name__)

RetrieverFn: TypeAlias = Callable[[str], list[RetrievalResult]]
RerankerFn: TypeAlias = Callable[[str, list[RetrievalResult]], list[RerankedResult]]

_REQUIRED_QUERY_FIELDS = frozenset(
    {
        "query_id",
        "question",
        "ticker",
        "form_type",
        "fiscal_year",
        "relevant_items",
        "relevant_chunk_ids",
        "notes",
    }
)


class EvalQuery(TypedDict):
    query_id: str
    question: str
    ticker: str
    form_type: str
    fiscal_year: str
    relevant_items: list[str]
    relevant_chunk_ids: list[str]
    notes: str


class EvalResult(TypedDict):
    query_id: str
    question: str
    stage: str
    k: int
    retrieved_ids: list[str]
    retrieved_items: list[str]
    relevant_items: list[str]
    recall_at_k: float
    precision_at_k: float
    reciprocal_rank: float
    first_relevant_rank: int | None
    hit: bool


class EvalReport(TypedDict):
    stage: str
    k: int
    n_queries: int
    mean_recall_at_k: float
    mean_precision_at_k: float
    mrr: float
    hit_rate: float
    per_query: list[EvalResult]


class ComparisonReport(TypedDict):
    retrieval: EvalReport
    reranking: EvalReport
    mrr_delta: float
    precision_delta: float
    recall_note: str


# ── Core metric functions (pure — no side effects, no I/O) ───────────────────


def _coverage_recall_at_k(
    retrieved_items: list[str],
    relevant_items: list[str],
    k: int,
) -> float:
    """Fraction of relevant sections with at least one representative in top-K."""
    if not relevant_items:
        return 0.0
    top_k_upper = {i.upper() for i in retrieved_items[:k]}
    covered = sum(1 for item in relevant_items if item.upper() in top_k_upper)
    return covered / len(relevant_items)


def _precision_at_k(
    retrieved_items: list[str],
    relevant_items: list[str],
    k: int,
) -> float:
    """Fraction of top-K chunks that come from relevant sections."""
    if k == 0:
        return 0.0
    top_k = retrieved_items[:k]
    relevant_upper = {i.upper() for i in relevant_items}
    return sum(1 for item in top_k if item.upper() in relevant_upper) / k


def _reciprocal_rank(
    retrieved_items: list[str],
    relevant_items: list[str],
) -> float:
    """1 / rank of first retrieved chunk from a relevant section, or 0.0."""
    relevant_upper = {i.upper() for i in relevant_items}
    for rank, item in enumerate(retrieved_items, start=1):
        if item.upper() in relevant_upper:
            return 1.0 / rank
    return 0.0


def _first_relevant_rank(
    retrieved_items: list[str],
    relevant_items: list[str],
) -> int | None:
    """Rank of first retrieved chunk from a relevant section, or None."""
    relevant_upper = {i.upper() for i in relevant_items}
    for rank, item in enumerate(retrieved_items, start=1):
        if item.upper() in relevant_upper:
            return rank
    return None


# ── Per-query evaluation ──────────────────────────────────────────────────────


def _eval_one(
    query: EvalQuery,
    retrieved_ids: list[str],
    retrieved_items: list[str],
    stage: str,
    k: int,
) -> EvalResult:
    """Compute all metrics for a single query given ordered retrieved IDs and items."""
    recall = _coverage_recall_at_k(retrieved_items, query["relevant_items"], k)
    precision = _precision_at_k(retrieved_items, query["relevant_items"], k)
    rr = _reciprocal_rank(retrieved_items, query["relevant_items"])
    first_rank = _first_relevant_rank(retrieved_items, query["relevant_items"])
    hit = first_rank is not None and first_rank <= k
    return EvalResult(
        query_id=query["query_id"],
        question=query["question"],
        stage=stage,
        k=k,
        retrieved_ids=retrieved_ids[:k],
        retrieved_items=retrieved_items[:k],
        relevant_items=query["relevant_items"],
        recall_at_k=recall,
        precision_at_k=precision,
        reciprocal_rank=rr,
        first_relevant_rank=first_rank,
        hit=hit,
    )


# ── Pipeline evaluation ───────────────────────────────────────────────────────


def evaluate_retrieval(
    queries: list[EvalQuery],
    retriever_fn: RetrieverFn,
    k: int = 20,
) -> EvalReport:
    """Evaluate retrieval-only quality over all queries.

    Calls retriever_fn once per query and computes item-level metrics at K=k
    (default 20 — the full pre-reranking candidate pool size).

    Args:
        queries: Ground-truth evaluation queries from load_queries().
        retriever_fn: Callable that accepts a question string and returns
            list[RetrievalResult], typically a partial of retrieve_chunks()
            with company, embedding_config, chunk_config, and chroma_root
            pre-bound.
        k: Evaluation cutoff. Metrics are computed on the top-k results.

    Returns:
        EvalReport with aggregate metrics and per-query EvalResult list.
    """
    results: list[EvalResult] = []
    for i, query in enumerate(queries):
        logger.info(
            "Retrieval eval [%d/%d]: %s", i + 1, len(queries), query["query_id"]
        )
        retrieved = retriever_fn(query["question"])
        retrieved_ids = [r["chunk_id"] for r in retrieved]
        retrieved_items = [r["item_number"] for r in retrieved]
        results.append(_eval_one(query, retrieved_ids, retrieved_items, "retrieval", k))
    return build_report(results, stage="retrieval", k=k)


def evaluate_reranking(
    queries: list[EvalQuery],
    retriever_fn: RetrieverFn,
    reranker_fn: RerankerFn,
    retrieval_k: int = 20,
    reranking_k: int = 5,
) -> EvalReport:
    """Evaluate retrieve+rerank quality over all queries.

    Calls retriever_fn (top_k=retrieval_k candidates) then reranker_fn
    (top_n=reranking_k) and computes item-level metrics at K=reranking_k.
    Both calls use the same retriever output to ensure a fair comparison.

    Args:
        queries: Ground-truth evaluation queries.
        retriever_fn: See evaluate_retrieval.
        reranker_fn: Callable that accepts (question, list[RetrievalResult])
            and returns list[RerankedResult], typically a partial of
            rerank_results() with top_n pre-bound.
        retrieval_k: How many candidates to retrieve before reranking.
        reranking_k: How many results to keep after reranking (eval cutoff).

    Returns:
        EvalReport with aggregate metrics and per-query EvalResult list.
    """
    results: list[EvalResult] = []
    for i, query in enumerate(queries):
        logger.info(
            "Reranking eval [%d/%d]: %s", i + 1, len(queries), query["query_id"]
        )
        retrieved = retriever_fn(query["question"])
        reranked = reranker_fn(query["question"], retrieved)
        retrieved_ids = [r["chunk_id"] for r in reranked]
        retrieved_items = [r["item_number"] for r in reranked]
        results.append(
            _eval_one(query, retrieved_ids, retrieved_items, "reranking", reranking_k)
        )
    return build_report(results, stage="reranking", k=reranking_k)


# ── Aggregation ───────────────────────────────────────────────────────────────


def build_report(
    results: list[EvalResult],
    stage: str,
    k: int,
) -> EvalReport:
    """Aggregate a list of per-query EvalResult into a summary EvalReport.

    Returns a zero-valued report when results is empty (no queries evaluated).
    """
    n = len(results)
    if n == 0:
        return EvalReport(
            stage=stage,
            k=k,
            n_queries=0,
            mean_recall_at_k=0.0,
            mean_precision_at_k=0.0,
            mrr=0.0,
            hit_rate=0.0,
            per_query=[],
        )
    mean_recall = sum(r["recall_at_k"] for r in results) / n
    mean_precision = sum(r["precision_at_k"] for r in results) / n
    mrr = sum(r["reciprocal_rank"] for r in results) / n
    hit_rate = sum(1 for r in results if r["hit"]) / n
    return EvalReport(
        stage=stage,
        k=k,
        n_queries=n,
        mean_recall_at_k=mean_recall,
        mean_precision_at_k=mean_precision,
        mrr=mrr,
        hit_rate=hit_rate,
        per_query=results,
    )


def compare_stages(
    retrieval: EvalReport,
    reranking: EvalReport,
) -> ComparisonReport:
    """Compare retrieval-only vs retrieve+rerank aggregate metrics.

    Computes MRR delta and Precision@K delta. Recall values are reported
    with a note because K differs between stages (K=20 vs K=5), making
    a raw Recall delta misleading.
    """
    mrr_delta = reranking["mrr"] - retrieval["mrr"]
    precision_delta = (
        reranking["mean_precision_at_k"] - retrieval["mean_precision_at_k"]
    )
    return ComparisonReport(
        retrieval=retrieval,
        reranking=reranking,
        mrr_delta=mrr_delta,
        precision_delta=precision_delta,
        recall_note=(
            f"Recall measured at K={retrieval['k']} (retrieval) "
            f"vs K={reranking['k']} (reranking) — "
            "a decrease is expected as K shrinks from 20 to 5."
        ),
    )


# ── Data loading ──────────────────────────────────────────────────────────────


def load_queries(path: Path) -> list[EvalQuery]:
    """Load and validate evaluation queries from a JSON file.

    Args:
        path: Path to a JSON file containing a list of query objects.

    Returns:
        List of EvalQuery TypedDicts.

    Raises:
        ValueError: If the file does not contain a JSON array, or if any
            query is missing a required field.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON array in {path}, got {type(raw).__name__}")
    queries: list[EvalQuery] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Query {i} is not a JSON object")
        missing = _REQUIRED_QUERY_FIELDS - set(item.keys())
        if missing:
            raise ValueError(
                f"Query {i} ({item.get('query_id', '?')!r}) missing fields: {missing}"
            )
        queries.append(
            EvalQuery(
                query_id=str(item["query_id"]),
                question=str(item["question"]),
                ticker=str(item["ticker"]),
                form_type=str(item["form_type"]),
                fiscal_year=str(item["fiscal_year"]),
                relevant_items=[str(x) for x in item["relevant_items"]],
                relevant_chunk_ids=[str(x) for x in item["relevant_chunk_ids"]],
                notes=str(item["notes"]),
            )
        )
    logger.info("Loaded %d evaluation queries from %s", len(queries), path)
    return queries
