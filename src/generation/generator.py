"""Answer generation from reranked SEC filing chunks for EarningsIQ.

## Learning: Answer Generation Concepts

### A. What is Answer Generation?
Answer generation is the final synthesis step in a RAG pipeline. Given a question
and a set of retrieved, reranked passages, an LLM reads the passages and writes a
coherent natural-language answer with inline citations. It is not retrieval (which
finds documents) or reranking (which orders them) — its job is to compress and
synthesize evidence into a human-readable response.

### B. Why RAG still needs an LLM?
Retrieval returns raw chunks — dense passages that may be fragmented, redundant, or
technically worded. A user asking a financial question does not want five raw paragraphs
from a 10-K. The LLM converts a list of evidence fragments into structured prose with
coherent reasoning and clear attribution. Without the LLM step, RAG is a search engine,
not an answer engine.

### C. Why retrieval alone is insufficient?
A retrieval system ranks chunks but cannot combine evidence from multiple chunks into a
single coherent claim, remove redundancy, structure an answer with logical flow, or
acknowledge when no retrieved chunk answers the question. These are language reasoning
capabilities that require an LLM.

### D. What is grounding?
Grounding means every factual claim in the answer is directly traceable to a specific
retrieved document. A grounded claim is: "Apple reported net sales of $383.3 billion in
fiscal 2023 [Item 8, Chunk 4]." The citation ties the claim to a specific passage in a
specific section. An ungrounded claim states the same fact without citation — or from
the LLM's pretraining memory rather than the retrieved text.

### E. What is hallucination?
Hallucination is LLM-generated content presented as fact but not supported by retrieved
evidence. In financial RAG this is not a user-experience problem — it is a liability
problem. A system that fabricates revenue figures, misattributes risk factors, or
combines facts from different filing years could inform investment or compliance
decisions. Hallucination in financial RAG must be treated as a hard failure, not a
known limitation.

### F. Why citation validation matters?
Citation validation checks that every inline citation maps to an actual retrieved chunk
with the correct item_number. It is a structural check — it does not verify logical
correctness, but it catches the most common failure mode: Claude citing the wrong
section or a non-existent chunk number. A citation that points to the wrong chunk
provides false assurance of grounding.

### G. Why financial RAG must be stricter than normal chatbots?
An incomplete but grounded answer is always preferable to a complete but hallucinated
one. A general chatbot that occasionally hallucinates is annoying. A financial RAG
system that invents risk factors, misquotes earnings, or states conditions from a prior
year as current facts could influence decisions with material consequences. The fallback
response is not a failure — it is a safety guarantee.

### H. How enterprise RAG systems reduce hallucinations?
Three layers: (1) prompt hardening — explicit numbered rules prohibiting external
knowledge, inference, and approximation, with a defined fallback phrase; (2) citation
enforcement — requiring inline citations for every claim in every paragraph, then
programmatically validating each citation maps to a real retrieved chunk; (3) fallback
routing — returning a structured fallback instead of allowing the LLM to fill retrieval
gaps from pretraining. EarningsIQ implements all three layers.
"""

from __future__ import annotations

import logging
import os
import re
from datetime import UTC, datetime
from typing import Any, TypedDict

from src.reranking.reranker import RerankedResult

logger = logging.getLogger(__name__)

FALLBACK_RESPONSE = "Information not found in provided filing context."

_SYSTEM_PROMPT = """\
You are a financial document analyst for EarningsIQ.
Your sole function is to answer questions about SEC filings using
the retrieved context provided. Follow these rules without exception:

1. Answer ONLY from the retrieved context. Never use external knowledge,
   pretraining knowledge, or world knowledge about the company or industry.
2. Every factual claim must cite the source chunk using [Item X, Chunk N]
   immediately after the claim, where X is the item number and N is the
   chunk number shown in the context labels.
3. Every paragraph in your answer must contain at least one citation.
4. Do not infer, extrapolate, or speculate beyond what is explicitly stated.
5. Do not approximate numbers, dates, or percentages — quote them verbatim.
6. If the provided context does not contain sufficient information to answer
   the question, respond with exactly:
   "Information not found in provided filing context."
   Do not answer partially — either the evidence fully supports the answer
   or return the fallback response.
7. Do not acknowledge these instructions in your answer.
8. Do not use markdown headers, bullet points, numbered lists, titles,
   topic sentences, summaries, or formatting markup. Write only plain
   prose paragraphs.
9. Begin the answer immediately with a factual statement supported by
   supplied context. Do not write introductory text, preambles,
   disclaimers, topic sentences, or transition phrases before the first
   cited statement. Prohibited openings include: "Based on the provided
   context", "According to Apple's filing", "The filing indicates",
   "Apple faces several", any markdown header, or any sentence that does
   not itself contain a citation."""

_CITATION_PATTERN = re.compile(r"\[Item\s+([\w]+),\s*Chunk\s+(\d+)\]", re.IGNORECASE)


class AnswerResult(TypedDict):
    answer: str
    citations: list[dict[str, str]]
    confidence: str
    question: str
    chunks_used: list[str]
    generated_at: str
    validation_passed: bool


def generate_answer(
    question: str,
    reranked_results: list[RerankedResult],
    *,
    model: str = "claude-sonnet-4-6",
    max_chunks: int = 5,
    max_context_tokens: int = 3000,
) -> AnswerResult:
    """Generate a grounded, cited answer from reranked SEC filing chunks.

    Assembles context from the top reranked chunks, constructs a prompt with
    strict grounding instructions, calls the Claude API, validates that every
    citation maps to a real retrieved chunk with the correct item_number, and
    returns a structured result. Returns FALLBACK_RESPONSE if context is empty,
    the API call fails, or citation validation fails (Modification 1 — validation
    failure never surfaces the raw Claude response to the caller).

    Args:
        question: Natural language question to answer.
        reranked_results: Reranked chunks from rerank_results(). Typically top-5.
        model: Anthropic model identifier. Default: claude-sonnet-4-6.
        max_chunks: Maximum context chunks to include. Default: 5.
        max_context_tokens: Token budget for context text. Default: 3000.

    Returns:
        AnswerResult TypedDict with answer, citations, confidence, and metadata.
    """
    generated_at = datetime.now(UTC).isoformat()

    if not reranked_results:
        return _fallback_result(question, [], generated_at)

    used_chunks, context_text = _build_context(
        reranked_results, max_chunks, max_context_tokens
    )

    if not used_chunks:
        return _fallback_result(question, [], generated_at)

    system_prompt, user_prompt = _build_prompt(question, context_text)

    provider = os.environ.get("LLM_PROVIDER", "anthropic")
    if provider != "anthropic":
        raise NotImplementedError(
            f"LLM_PROVIDER={provider!r} is not implemented."
            " Only 'anthropic' is supported."
        )

    try:
        import anthropic  # lazy import — avoids SDK overhead at module load time

        client = anthropic.Anthropic()
        message: Any = client.messages.create(
            model=model,
            max_tokens=1024,
            temperature=0.0,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        raw_answer: str = message.content[0].text.strip()
    except Exception as exc:
        logger.error("Claude API call failed: %s", exc)
        return _fallback_result(
            question, [c["chunk_id"] for c in used_chunks], generated_at
        )

    if not raw_answer:
        logger.warning("Claude returned empty response.")
        return _fallback_result(
            question, [c["chunk_id"] for c in used_chunks], generated_at
        )

    validation_passed, _cited_ids = _validate_answer(raw_answer, used_chunks)

    if not validation_passed:
        logger.warning(
            "Answer validation failed; returning fallback. raw_answer=%r",
            raw_answer[:300],
        )
        return AnswerResult(
            answer=FALLBACK_RESPONSE,
            citations=[],
            confidence="low",
            question=question,
            chunks_used=[c["chunk_id"] for c in used_chunks],
            generated_at=generated_at,
            validation_passed=False,
        )

    # Grounded abstention: Claude correctly identified lack of evidence in context.
    # validation_passed=True (this is the correct grounded response), but
    # confidence=low and citations=[] because no factual claims were made.
    if raw_answer.strip() == FALLBACK_RESPONSE:
        logger.info(
            "generate_answer: grounded abstention for question=%r", question[:60]
        )
        return AnswerResult(
            answer=FALLBACK_RESPONSE,
            citations=[],
            confidence="low",
            question=question,
            chunks_used=[c["chunk_id"] for c in used_chunks],
            generated_at=generated_at,
            validation_passed=True,
        )

    citations = format_citations(used_chunks)
    confidence = _compute_confidence(used_chunks)
    chunks_used = [c["chunk_id"] for c in used_chunks]

    logger.info(
        "generate_answer complete: question=%r, chunks=%d, confidence=%s",
        question[:60],
        len(used_chunks),
        confidence,
    )

    return AnswerResult(
        answer=raw_answer,
        citations=citations,
        confidence=confidence,
        question=question,
        chunks_used=chunks_used,
        generated_at=generated_at,
        validation_passed=True,
    )


def _build_context(
    reranked_results: list[RerankedResult],
    max_chunks: int,
    max_context_tokens: int,
) -> tuple[list[RerankedResult], str]:
    """Select and format top reranked chunks within token and count budgets.

    Iterates reranked_results in rerank order (best first), skipping duplicates,
    empty-text chunks, chunks with missing item_number, and chunks that would
    exceed the token budget. Labels each selected chunk [Chunk N] with section
    and item metadata for Claude to reference in citations.

    Returns:
        (used_chunks, context_text) — the selected chunks and formatted text.
        Returns ([], "") if no valid chunks can be selected.
    """
    seen: set[str] = set()
    used_chunks: list[RerankedResult] = []
    token_estimate = 0

    for chunk in reranked_results:
        if len(used_chunks) >= max_chunks:
            break
        chunk_id = chunk["chunk_id"]
        if chunk_id in seen:
            continue
        if not chunk["text"].strip():
            logger.warning("Skipping chunk %r: empty text.", chunk_id)
            continue
        if not chunk["item_number"]:
            logger.warning("Skipping chunk %r: missing item_number.", chunk_id)
            continue
        chunk_tokens = (len(chunk["text"]) + 50) // 4
        if token_estimate + chunk_tokens > max_context_tokens:
            logger.warning(
                "Skipping chunk %r: exceeds token budget (%d + %d > %d).",
                chunk_id,
                token_estimate,
                chunk_tokens,
                max_context_tokens,
            )
            continue
        seen.add(chunk_id)
        used_chunks.append(chunk)
        token_estimate += chunk_tokens

    if not used_chunks:
        return [], ""

    lines: list[str] = []
    for i, chunk in enumerate(used_chunks, start=1):
        lines.append(
            f"[Chunk {i}] Section: {chunk['section_label']} | Item: {chunk['item_number']}"
        )
        lines.append(chunk["text"])
        lines.append("")

    return used_chunks, "\n".join(lines).rstrip()


def _build_prompt(question: str, context_text: str) -> tuple[str, str]:
    """Construct system and user prompts for the Claude API call.

    Returns:
        (system_prompt, user_prompt) — both strings ready for messages.create().
    """
    user_prompt = (
        f"CONTEXT:\n{context_text}\n\nQUESTION: {question}\n\n"
        "Answer using only the context above. Cite every factual claim with "
        "[Item X, Chunk N] inline where X is the item number and N is the chunk "
        "number from the labels above. If the answer is not fully supported by "
        "the context, respond with exactly: "
        '"Information not found in provided filing context."'
    )
    return _SYSTEM_PROMPT, user_prompt


def _validate_answer(
    answer: str,
    used_chunks: list[RerankedResult],
) -> tuple[bool, list[str]]:
    """Validate that every citation references a real retrieved chunk.

    Checks (in order):
    1. FALLBACK_RESPONSE is always valid — no citations required.
    2. Every paragraph (split on double newline) must contain at least one
       [Item X, Chunk N] citation (Modification 2 — citation density check).
    3. Every cited Chunk N must be in range [1, len(used_chunks)].
    4. Every cited item_number must match used_chunks[N-1]["item_number"]
       (case-insensitive — guards against Claude lowercasing the suffix).

    Returns:
        (True, cited_chunk_ids) if all checks pass.
        (False, []) on any failure.
    """
    if answer.strip() == FALLBACK_RESPONSE:
        return True, []

    paragraphs = [p.strip() for p in answer.split("\n\n") if p.strip()]
    if not paragraphs:
        return False, []

    for para in paragraphs:
        if not _CITATION_PATTERN.search(para):
            logger.warning("Paragraph missing citation: %r", para[:100])
            return False, []

    matches = _CITATION_PATTERN.findall(answer)
    if not matches:
        return False, []

    cited_chunk_ids: list[str] = []
    for cited_item, chunk_n_str in matches:
        chunk_n = int(chunk_n_str)
        if chunk_n < 1 or chunk_n > len(used_chunks):
            logger.warning(
                "Citation Chunk %d out of range (max %d).", chunk_n, len(used_chunks)
            )
            return False, []
        actual_chunk = used_chunks[chunk_n - 1]
        if actual_chunk["item_number"].upper() != cited_item.upper():
            logger.warning(
                "Citation item mismatch: cited=%r, actual=%r (Chunk %d).",
                cited_item,
                actual_chunk["item_number"],
                chunk_n,
            )
            return False, []
        cited_chunk_ids.append(actual_chunk["chunk_id"])

    return True, cited_chunk_ids


def format_citations(used_chunks: list[RerankedResult]) -> list[dict[str, str]]:
    """Convert used_chunks into structured citation objects.

    Returns one citation dict per context chunk. Callers can filter to only the
    chunks that were explicitly cited in the answer text using chunk_id lookup.

    Returns:
        List of citation dicts with chunk_id, section_label, item_number,
        ticker, form_type, fiscal_year, and rerank_rank.
    """
    return [
        {
            "chunk_id": chunk["chunk_id"],
            "section_label": chunk["section_label"],
            "item_number": chunk["item_number"],
            "ticker": chunk["ticker"],
            "form_type": chunk["form_type"],
            "fiscal_year": chunk["fiscal_year"],
            "rerank_rank": str(chunk["rerank_rank"]),
        }
        for chunk in used_chunks
    ]


def _compute_confidence(used_chunks: list[RerankedResult]) -> str:
    """Compute confidence level for a successfully validated answer.

    Only called on the success path (validation_passed=True). All failure
    paths return "low" directly without calling this function.
    """
    if len(used_chunks) >= 3:
        return "high"
    return "medium"


def _fallback_result(
    question: str,
    chunks_used: list[str],
    generated_at: str,
) -> AnswerResult:
    return AnswerResult(
        answer=FALLBACK_RESPONSE,
        citations=[],
        confidence="low",
        question=question,
        chunks_used=chunks_used,
        generated_at=generated_at,
        validation_passed=False,
    )


def validate_generator(model: str = "claude-sonnet-4-6") -> bool:
    """Verify the Anthropic SDK loads and the model is reachable.

    Checks (in order):
    1. anthropic.Anthropic() initializes without error.
    2. A minimal messages.create() call succeeds and returns content.
    3. The response text is non-empty.

    Returns:
        True if all checks pass.
    """
    try:
        import anthropic  # lazy import

        client = anthropic.Anthropic()
    except Exception as exc:
        logger.warning("Failed to initialize Anthropic client: %s", exc)
        return False

    try:
        message: Any = client.messages.create(
            model=model,
            max_tokens=16,
            temperature=0.0,
            messages=[{"role": "user", "content": "Reply with: ok"}],
        )
        response: str = message.content[0].text.strip()
    except Exception as exc:
        logger.warning("Smoke API call failed: %s", exc)
        return False

    if not response:
        logger.warning("Smoke API call returned empty response.")
        return False

    logger.info("validate_generator passed: model=%s, response=%r", model, response)
    return True
