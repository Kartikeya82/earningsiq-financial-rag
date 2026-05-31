"""End-to-end RAG pipeline verification for EarningsIQ.

Exercises the full pipeline: Question -> Retrieval -> Reranking -> Generation -> Validation
against AAPL FY2023 10-K using the real Anthropic API.

Usage:
    python run_end_to_end.py

Requires ANTHROPIC_API_KEY set in .env or the shell environment.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from src.config import ChunkConfig, CompanyConfig, Config, EmbeddingConfig
from src.generation.generator import (
    FALLBACK_RESPONSE,
    AnswerResult,
    generate_answer,
    validate_generator,
)
from src.reranking.reranker import RerankedResult, rerank_results, validate_reranker
from src.retrieval.retriever import RetrievalResult, retrieve_chunks, validate_retriever

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

SEP = "=" * 72
THIN = "-" * 72

# ── Questions ────────────────────────────────────────────────────────────────

POSITIVE_QUESTIONS: list[str] = [
    "What are Apple's major revenue risks?",
    "How does Apple generate revenue from its products and services?",
    "What competition risks does Apple face?",
    "What supply chain risks are disclosed in Apple's filing?",
    "What macroeconomic risks affect Apple's business?",
]

NEGATIVE_QUESTIONS: list[str] = [
    "What is Apple's FY2025 tax rate?",
    "What acquisitions did Apple make in 2025?",
    "What will Apple's revenue be next year?",
]

# ── Result classification ────────────────────────────────────────────────────

ResultClass = Literal["CITED_ANSWER", "GROUNDED_ABSTENTION", "VALIDATION_FAILURE"]


def classify(result: AnswerResult) -> ResultClass:
    if not result["validation_passed"]:
        return "VALIDATION_FAILURE"
    if result["answer"].strip() == FALLBACK_RESPONSE:
        return "GROUNDED_ABSTENTION"
    return "CITED_ANSWER"


# ── Per-question result container ────────────────────────────────────────────


@dataclass
class RunResult:
    question: str
    q_type: Literal["POSITIVE", "NEGATIVE"]
    retrieval: list[RetrievalResult]
    reranked: list[RerankedResult]
    answer: AnswerResult
    classification: ResultClass


# ── Pipeline execution ───────────────────────────────────────────────────────


def run_question(
    question: str,
    q_type: Literal["POSITIVE", "NEGATIVE"],
    company: CompanyConfig,
    embedding_config: EmbeddingConfig,
    chunk_config: ChunkConfig,
    chroma_root: Path,
) -> RunResult:
    retrieval = retrieve_chunks(
        query=question,
        company=company,
        embedding_config=embedding_config,
        chunk_config=chunk_config,
        chroma_root=chroma_root,
        top_k=20,
        form_type="10-K",
        fiscal_year="FY2023",
    )
    reranked = rerank_results(question, retrieval, top_n=5)
    answer = generate_answer(question, reranked)
    return RunResult(
        question=question,
        q_type=q_type,
        retrieval=retrieval,
        reranked=reranked,
        answer=answer,
        classification=classify(answer),
    )


# ── Output formatting ────────────────────────────────────────────────────────


def _movement_label(retrieval_rank: int, rerank_rank: int) -> str:
    delta = retrieval_rank - rerank_rank
    if delta > 0:
        return f"^{delta}"
    if delta < 0:
        return f"v{abs(delta)}"
    return "= 0"


def print_result(r: RunResult, num: int, total: int) -> None:
    print(f"\n{SEP}")
    print(f"QUESTION {num}/{total}: {r.question}")
    print(f"TYPE    : {r.q_type}")
    print(SEP)

    # Retrieval
    top_retrieval = r.retrieval[:5]
    print(f"\nRETRIEVAL  (showing top {len(top_retrieval)} of {len(r.retrieval)} candidates)")
    for c in top_retrieval:
        print(
            f"  Rank {c['rank']:2d} | Score: {c['score']:.4f} | "
            f"Item: {c['item_number']:<4} | {c['section_label'][:48]}"
        )
        print(f"         ChunkID: {c['chunk_id']}")

    # Rerank
    print(f"\nRERANK  ({len(r.reranked)} selected from 20 candidates)")
    for rc in r.reranked:
        mv = _movement_label(rc["retrieval_rank"], rc["rerank_rank"])
        print(
            f"  Rerank {rc['rerank_rank']:2d} <- Retrieval {rc['retrieval_rank']:2d}"
            f" ({mv:>4}) | Score: {rc['rerank_score']:8.3f} | Item: {rc['item_number']}"
        )

    # Generation
    answer_text = r.answer["answer"]
    display_text = answer_text[:600] + ("..." if len(answer_text) > 600 else "")
    print(f"\nGENERATION")
    print(f"  Answer     : {display_text}")
    print(f"  Confidence : {r.answer['confidence']}")
    print(f"  Validation : {'PASSED' if r.answer['validation_passed'] else 'FAILED'}")
    print(f"  Chunks Used: {len(r.answer['chunks_used'])}")

    # Citations
    if r.answer["citations"]:
        print(f"\nCITATIONS  ({len(r.answer['citations'])} context chunks)")
        for c in r.answer["citations"]:
            print(
                f"  [Rank {c['rerank_rank']}] {c['chunk_id']} | "
                f"Item {c['item_number']} | {c['section_label'][:45]}"
            )
    else:
        print("\nCITATIONS  (none)")

    # Result verdict
    cls = r.classification
    if cls == "CITED_ANSWER":
        verdict = "PASS -- Cited Answer"
    elif cls == "GROUNDED_ABSTENTION":
        verdict = "PASS -- Grounded Abstention (correct: evidence absent)"
    else:
        verdict = "FAIL -- Validation Failure"
    print(f"\nRESULT: {verdict}")
    print(THIN)


# ── Component validation ─────────────────────────────────────────────────────


def validate_components(
    embedding_config: EmbeddingConfig,
    chunk_config: ChunkConfig,
    chroma_root: Path,
) -> bool:
    print(f"\n{SEP}")
    print("COMPONENT VALIDATION")
    print(SEP)
    print("  (Models load from local cache; first-time run may trigger download.)\n")

    ok_retriever = validate_retriever(embedding_config, chunk_config, chroma_root)
    print(f"  Retriever : {'OK' if ok_retriever else 'FAIL'}")

    ok_reranker = validate_reranker()
    print(f"  Reranker  : {'OK' if ok_reranker else 'FAIL'}")

    ok_generator = validate_generator()
    print(f"  Generator : {'OK' if ok_generator else 'FAIL'}")

    all_ok = ok_retriever and ok_reranker and ok_generator
    status = "ALL COMPONENTS VALIDATED" if all_ok else "COMPONENT VALIDATION FAILED -- aborting"
    print(f"\n  Status: {status}")
    return all_ok


# ── Summary report ───────────────────────────────────────────────────────────


def print_summary(results: list[RunResult]) -> None:
    total = len(results)
    cited = sum(1 for r in results if r.classification == "CITED_ANSWER")
    abstained = sum(1 for r in results if r.classification == "GROUNDED_ABSTENTION")
    failed = sum(1 for r in results if r.classification == "VALIDATION_FAILURE")
    passed = cited + abstained

    positives = [r for r in results if r.q_type == "POSITIVE"]
    negatives = [r for r in results if r.q_type == "NEGATIVE"]
    positive_cited = sum(1 for r in positives if r.classification == "CITED_ANSWER")
    negative_abstained = sum(1 for r in negatives if r.classification == "GROUNDED_ABSTENTION")
    val_rate = 100.0 * passed / total if total > 0 else 0.0

    print(f"\n{SEP}")
    print("END-TO-END VERIFICATION SUMMARY")
    print(SEP)
    print(f"Questions tested       : {total}  ({len(positives)} positive, {len(negatives)} negative)")
    print(f"Passed                 : {passed}  (cited answers + grounded abstentions)")
    print(f"  Cited Answers        : {cited}")
    print(f"  Grounded Abstentions : {abstained}")
    print(f"Validation Failures    : {failed}")
    print(f"Validation success rate: {val_rate:.1f}%")
    print()
    print(f"Positive questions answered : {positive_cited}/{len(positives)}")
    print(f"Negative questions abstained: {negative_abstained}/{len(negatives)}")

    print(f"\n{THIN}")
    print("STRENGTHS")
    if positive_cited == len(positives):
        print("  + All positive questions answered with inline citations")
    if negative_abstained == len(negatives):
        print("  + All negative questions produced grounded abstentions (no hallucination)")
    if failed == 0:
        print("  + Zero validation failures")
    if positive_cited < len(positives):
        print(f"  - {len(positives) - positive_cited} positive question(s) did not yield cited answers")

    print(f"\n{THIN}")
    print("WEAKNESSES / REMAINING RISKS")
    has_weakness = False
    if positive_cited < len(positives):
        has_weakness = True
        print(f"  - {len(positives) - positive_cited} positive question(s) returned abstention or failure")
    if negative_abstained < len(negatives):
        has_weakness = True
        unexpected = len(negatives) - negative_abstained
        print(
            f"  - {unexpected} negative question(s) returned an answer (review for hallucination risk)"
        )
    if failed > 0:
        has_weakness = True
        print(f"  - {failed} validation failure(s) — review WARNING logs for citation errors")
    if not has_weakness:
        print("  None detected in this run.")
    print("  - Single filing (AAPL FY2023 10-K) — multi-filing robustness not yet tested")
    print("  - Reranking quality delta (Phase 5 vs Phase 6 MRR) not yet measured")

    print(f"\n{THIN}")
    print("PHASE 8 READINESS")
    if failed == 0 and positive_cited >= 4:
        print("  READY -- Pipeline verified end-to-end. Phase 8 can begin.")
    elif failed == 0:
        print("  CONDITIONAL -- No failures, but review positive answer quality before Phase 8.")
    else:
        print("  NOT READY -- Fix validation failures before Phase 8.")
    print(SEP)


# ── Entry point ──────────────────────────────────────────────────────────────


def main() -> None:
    config = Config()
    embedding_config = config.get_active_embedding_config()
    chunk_config = config.get_active_chunk_config()
    chroma_root = config.DATA_DIR / "chroma"

    companies = config.get_enabled_companies()
    aapl = next((c for c in companies if c.ticker == "AAPL"), None)
    if aapl is None:
        print("ERROR: AAPL not found in enabled companies (companies.yaml).")
        sys.exit(1)

    print(f"\n{SEP}")
    print("EarningsIQ -- End-to-End RAG Verification")
    print(SEP)
    print(f"  Company   : {aapl.name} ({aapl.ticker})")
    print(f"  Filing    : 10-K  FY2023")
    print(f"  Embedding : {embedding_config.name}  ({embedding_config.model_id})")
    print(f"  Chunks    : {chunk_config.name}  (cs{chunk_config.chunk_size}_co{chunk_config.chunk_overlap})")
    print(f"  ChromaDB  : {chroma_root}")
    print(f"  Questions : {len(POSITIVE_QUESTIONS)} positive  +  {len(NEGATIVE_QUESTIONS)} negative")

    if not validate_components(embedding_config, chunk_config, chroma_root):
        sys.exit(1)

    all_questions: list[tuple[str, Literal["POSITIVE", "NEGATIVE"]]] = [
        (q, "POSITIVE") for q in POSITIVE_QUESTIONS
    ] + [(q, "NEGATIVE") for q in NEGATIVE_QUESTIONS]

    results: list[RunResult] = []
    total = len(all_questions)

    for i, (question, q_type) in enumerate(all_questions, start=1):
        print(f"\n[{i}/{total}] {q_type}: {question}")
        r = run_question(
            question=question,
            q_type=q_type,
            company=aapl,
            embedding_config=embedding_config,
            chunk_config=chunk_config,
            chroma_root=chroma_root,
        )
        print_result(r, i, total)
        results.append(r)

    print_summary(results)


if __name__ == "__main__":
    main()
