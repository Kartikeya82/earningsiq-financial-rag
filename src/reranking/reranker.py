"""Cross-encoder reranking over retrieval candidates for EarningsIQ.

## Learning: Cross-Encoder Reranking Concepts

### A. What is a cross-encoder?
A cross-encoder takes a (query, document) pair as a single concatenated input
and produces one relevance score. Every transformer layer attends to all query
tokens and all document tokens simultaneously, so the model understands the
relationship between them rather than comparing independent vectors. The output
is a scalar logit — higher means more relevant, but the values are unbounded
(not probabilities).

### B. How is it different from embeddings?
A bi-encoder (like BGE) encodes query and document independently into fixed-
length vectors; similarity is computed as cosine or dot-product after encoding.
The two sides never interact during the forward pass, so the model cannot see
the query when deciding what matters in the document. A cross-encoder
concatenates the pair before the first layer, giving every attention head full
access to both sides. This is much more accurate but requires a full forward
pass per pair — O(K) at query time versus O(1) for ANN lookup.

### C. Why retrieve first and rerank second?
Running the cross-encoder over the full collection would be ~75× slower than
running it over 20 candidates. Embedding-based retrieval acts as a cheap, high-
recall filter. The cross-encoder then applies expensive, high-precision scoring
only to the candidates that survived the filter. Retrieve-then-rerank preserves
the speed of ANN search while gaining the accuracy of pair-level attention.

### D. Computational tradeoffs
ms-marco-MiniLM-L-6-v2 on CPU: ~200ms for 20 pairs. Over a full 378-chunk
collection: ~3,800ms. Limiting candidates to top-20 adds ~200ms latency.
Returning top-5 bounds Phase 7 context assembly cost regardless of collection
size. model.predict() runs all pairs in one batched call — no per-pair overhead.

### E. Expected quality improvement
Cross-encoders consistently outperform bi-encoders by 5–15% nDCG@10 on MS
MARCO benchmarks. In practice: an embedding model may rank a highly relevant
chunk at position 4 because its surface wording does not closely match the query
vector. The cross-encoder promotes it to position 1 because it attends to the
full semantic relationship. Expected improvement: MRR +0.05–0.15 over Phase 5
baseline scores (0.63–0.73 observed in live validation).
"""

from __future__ import annotations

import logging
import math
from typing import Any, TypedDict

from src.retrieval.retriever import RetrievalResult

logger = logging.getLogger(__name__)


class RerankedResult(TypedDict):
    chunk_id: str
    text: str
    retrieval_score: float
    retrieval_rank: int
    ticker: str
    company_name: str
    form_type: str
    fiscal_year: str
    section_label: str
    item_number: str
    block_index: int
    chunk_index: int
    rerank_score: float
    rerank_rank: int


def rerank_results(
    query: str,
    candidates: list[RetrievalResult],
    model_id: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    top_n: int = 5,
) -> list[RerankedResult]:
    """Rerank retrieval candidates using a cross-encoder model.

    Scores each (query, chunk_text) pair independently with the cross-encoder,
    sorts descending by rerank_score, and returns the top-N results. All
    original retrieval metadata is preserved; rerank_score and rerank_rank are
    added. Scores are cross-encoder logits — unbounded, not probabilities.

    Args:
        query: Natural language question passed to the cross-encoder.
        candidates: Retrieved chunks from retrieve_chunks(). Typically top-20.
        model_id: HuggingFace model identifier for the cross-encoder.
        top_n: Number of results to return after reranking. Default 5.

    Returns:
        List of RerankedResult dicts sorted descending by rerank_score, ranked
        1…N. Returns an empty list if candidates is empty. Returns all
        candidates if top_n exceeds the candidate count.
    """
    if not candidates:
        return []

    from sentence_transformers import (
        CrossEncoder,  # lazy import — avoids slow model load at import time
    )

    model = CrossEncoder(model_id)
    pairs = [(query, r["text"]) for r in candidates]
    raw_scores: Any = model.predict(pairs)
    scores: list[float] = [float(s) for s in raw_scores]

    scored: list[tuple[RetrievalResult, float]] = list(
        zip(candidates, scores, strict=True)
    )
    scored.sort(key=lambda x: x[1], reverse=True)

    results: list[RerankedResult] = []
    for rerank_rank, (candidate, rerank_score) in enumerate(scored[:top_n], start=1):
        results.append(
            RerankedResult(
                chunk_id=candidate["chunk_id"],
                text=candidate["text"],
                retrieval_score=candidate["score"],
                retrieval_rank=candidate["rank"],
                ticker=candidate["ticker"],
                company_name=candidate["company_name"],
                form_type=candidate["form_type"],
                fiscal_year=candidate["fiscal_year"],
                section_label=candidate["section_label"],
                item_number=candidate["item_number"],
                block_index=candidate["block_index"],
                chunk_index=candidate["chunk_index"],
                rerank_score=rerank_score,
                rerank_rank=rerank_rank,
            )
        )

    logger.info(
        "Reranked %d candidates → top %d (query=%r, model=%s)",
        len(candidates),
        len(results),
        query[:60],
        model_id,
    )
    return results


def validate_reranker(
    model_id: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> bool:
    """Verify the cross-encoder model loads and produces finite scores.

    Checks (in order):
    1. CrossEncoder(model_id) loads without error.
    2. model.predict([(smoke_query, smoke_passage)]) returns a result.
    3. Score converts to a finite float (not NaN or inf).

    Args:
        model_id: HuggingFace model identifier for the cross-encoder.

    Returns:
        True if all checks pass.
    """
    try:
        from sentence_transformers import CrossEncoder  # lazy import

        model = CrossEncoder(model_id)
    except Exception as exc:
        logger.warning("Failed to load CrossEncoder %r: %s", model_id, exc)
        return False

    try:
        raw: Any = model.predict(
            [
                (
                    "What are the company's primary revenue risks?",
                    "The company faces credit risk.",
                )
            ]
        )
        score = float(raw[0])
    except Exception as exc:
        logger.warning("Smoke predict failed for model %r: %s", model_id, exc)
        return False

    if not math.isfinite(score):
        logger.warning("Smoke score is not finite: %s (model=%s)", score, model_id)
        return False

    logger.info("validate_reranker passed: model=%s, smoke_score=%.4f", model_id, score)
    return True
