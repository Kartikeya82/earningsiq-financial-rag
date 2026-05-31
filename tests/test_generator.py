"""Tests for src/generation/generator.py."""

from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from src.generation.generator import (
    FALLBACK_RESPONSE,
    _build_context,
    _build_prompt,
    _validate_answer,
    format_citations,
    generate_answer,
    validate_generator,
)
from src.reranking.reranker import RerankedResult


def _make_reranked_results(n: int, item_number: str = "1A") -> list[RerankedResult]:
    """Build n RerankedResult dicts for testing."""
    return [
        RerankedResult(
            chunk_id=f"AAPL_10-K_FY2023_0_{i}",
            text=f"Risk factor text {i}. Contains financial information about Apple.",
            retrieval_score=round(0.9 - i * 0.05, 4),
            retrieval_rank=i + 1,
            rerank_score=round(7.0 - i * 0.5, 4),
            rerank_rank=i + 1,
            ticker="AAPL",
            company_name="Apple Inc.",
            form_type="10-K",
            fiscal_year="FY2023",
            section_label="Item 1A. Risk Factors",
            item_number=item_number,
            block_index=1,
            chunk_index=i,
        )
        for i in range(n)
    ]


def _make_mock_client(answer_text: str) -> MagicMock:
    """Build a mock Anthropic client that returns answer_text."""
    mock_content = MagicMock()
    mock_content.text = answer_text
    mock_message = MagicMock()
    mock_message.content = [mock_content]
    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_message
    return mock_client


class TestGenerateAnswer:
    def test_returns_answer_result_with_all_fields(self) -> None:
        candidates = _make_reranked_results(3)
        answer = "Apple faces macroeconomic risks [Item 1A, Chunk 1]."
        mock_client = _make_mock_client(answer)
        with patch("anthropic.Anthropic", return_value=mock_client):
            result = generate_answer("What are Apple's risks?", candidates)
        required = {
            "answer",
            "citations",
            "confidence",
            "question",
            "chunks_used",
            "generated_at",
            "validation_passed",
        }
        assert required == set(result.keys())

    def test_empty_reranked_results_returns_fallback(self) -> None:
        result = generate_answer("What are Apple's risks?", [])
        assert result["answer"] == FALLBACK_RESPONSE
        assert result["validation_passed"] is False
        assert result["confidence"] == "low"
        assert result["chunks_used"] == []

    def test_claude_api_error_returns_fallback(self) -> None:
        candidates = _make_reranked_results(3)
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = Exception("connection error")
        with patch("anthropic.Anthropic", return_value=mock_client):
            result = generate_answer("What are Apple's risks?", candidates)
        assert result["answer"] == FALLBACK_RESPONSE
        assert result["validation_passed"] is False
        assert result["confidence"] == "low"

    def test_answer_with_valid_citations_is_returned(self) -> None:
        candidates = _make_reranked_results(3)
        answer = "Apple faces macroeconomic risks [Item 1A, Chunk 1]."
        mock_client = _make_mock_client(answer)
        with patch("anthropic.Anthropic", return_value=mock_client):
            result = generate_answer("What are Apple's risks?", candidates)
        assert result["answer"] == answer
        assert result["validation_passed"] is True

    def test_generated_at_is_iso_timestamp(self) -> None:
        candidates = _make_reranked_results(3)
        answer = "Apple faces risks [Item 1A, Chunk 1]."
        mock_client = _make_mock_client(answer)
        with patch("anthropic.Anthropic", return_value=mock_client):
            result = generate_answer("What are Apple's risks?", candidates)
        datetime.fromisoformat(result["generated_at"])

    def test_validation_failure_returns_fallback_not_raw_answer(self) -> None:
        candidates = _make_reranked_results(3)
        # No citations — validation will fail (Modification 1: must return fallback)
        raw_answer = (
            "Apple faces risks including market competition and supply chain issues."
        )
        mock_client = _make_mock_client(raw_answer)
        with patch("anthropic.Anthropic", return_value=mock_client):
            result = generate_answer("What are Apple's risks?", candidates)
        assert result["answer"] == FALLBACK_RESPONSE
        assert result["answer"] != raw_answer
        assert result["validation_passed"] is False
        assert result["confidence"] == "low"

    def test_unsupported_llm_provider_raises(self) -> None:
        candidates = _make_reranked_results(3)
        with patch.dict("os.environ", {"LLM_PROVIDER": "openai"}):
            with pytest.raises(NotImplementedError, match="LLM_PROVIDER"):
                generate_answer("What are Apple's risks?", candidates)

    def test_grounded_abstention_has_low_confidence_and_no_citations(self) -> None:
        # When Claude correctly identifies lack of evidence and returns FALLBACK_RESPONSE,
        # validation must PASS but confidence=low and citations must be empty.
        candidates = _make_reranked_results(3)
        mock_client = _make_mock_client(FALLBACK_RESPONSE)
        with patch("anthropic.Anthropic", return_value=mock_client):
            result = generate_answer("What is Apple's FY2025 revenue?", candidates)
        assert result["answer"] == FALLBACK_RESPONSE
        assert result["validation_passed"] is True
        assert result["confidence"] == "low"
        assert result["citations"] == []


class TestBuildContext:
    def test_max_chunks_cap_respected(self) -> None:
        candidates = _make_reranked_results(10)
        used_chunks, _ = _build_context(
            candidates, max_chunks=3, max_context_tokens=3000
        )
        assert len(used_chunks) == 3

    def test_token_budget_drops_oversized_chunks(self) -> None:
        candidates = _make_reranked_results(3)
        # Budget of 10 tokens — each chunk is ~25 tokens; all will be skipped
        used_chunks, _ = _build_context(candidates, max_chunks=5, max_context_tokens=10)
        assert len(used_chunks) == 0

    def test_deduplication_removes_duplicate_chunk_ids(self) -> None:
        # _make_reranked_results(2) gives chunks 0 and 1
        # _make_reranked_results(1) gives chunk 0 again (same chunk_id)
        candidates = _make_reranked_results(2) + _make_reranked_results(1)
        used_chunks, _ = _build_context(
            candidates, max_chunks=5, max_context_tokens=3000
        )
        chunk_ids = [c["chunk_id"] for c in used_chunks]
        assert len(chunk_ids) == len(set(chunk_ids))
        assert len(used_chunks) == 2

    def test_context_text_contains_section_and_item_labels(self) -> None:
        candidates = _make_reranked_results(2)
        _, context_text = _build_context(
            candidates, max_chunks=2, max_context_tokens=3000
        )
        assert "[Chunk 1]" in context_text
        assert "[Chunk 2]" in context_text
        assert "Item 1A. Risk Factors" in context_text
        assert "Item: 1A" in context_text


class TestBuildPrompt:
    def test_returns_two_strings(self) -> None:
        system_prompt, user_prompt = _build_prompt("test question", "test context")
        assert isinstance(system_prompt, str)
        assert isinstance(user_prompt, str)

    def test_user_prompt_contains_question(self) -> None:
        question = "What are Apple's revenue risks?"
        _, user_prompt = _build_prompt(question, "context text")
        assert question in user_prompt

    def test_system_prompt_contains_grounding_instruction(self) -> None:
        system_prompt, _ = _build_prompt("test question", "test context")
        lower = system_prompt.lower()
        assert "only" in lower or "never" in lower

    def test_system_prompt_contains_rules_8_and_9(self) -> None:
        # Rule 8: prohibit markdown / formatting markup
        # Rule 9: prohibit introductory preamble before first cited claim
        system_prompt, _ = _build_prompt("test question", "test context")
        assert "8." in system_prompt
        assert "9." in system_prompt
        assert "markdown" in system_prompt.lower()
        assert "preamble" in system_prompt.lower()


class TestValidateAnswer:
    def test_valid_citations_pass(self) -> None:
        chunks = _make_reranked_results(3)
        answer = "Apple faces macroeconomic risks [Item 1A, Chunk 1]."
        passed, cited_ids = _validate_answer(answer, chunks)
        assert passed is True
        assert "AAPL_10-K_FY2023_0_0" in cited_ids

    def test_chunk_index_out_of_range_fails(self) -> None:
        chunks = _make_reranked_results(3)
        answer = "Apple faces risks [Item 1A, Chunk 99]."
        passed, _ = _validate_answer(answer, chunks)
        assert passed is False

    def test_item_number_mismatch_fails(self) -> None:
        chunks = _make_reranked_results(3)  # item_number="1A"
        answer = "Apple reported revenue [Item 8, Chunk 1]."
        passed, _ = _validate_answer(answer, chunks)
        assert passed is False

    def test_fallback_response_passes_validation(self) -> None:
        chunks = _make_reranked_results(3)
        passed, cited_ids = _validate_answer(FALLBACK_RESPONSE, chunks)
        assert passed is True
        assert cited_ids == []

    def test_uncited_paragraph_fails_validation(self) -> None:
        # Modification 2: every paragraph must have at least one citation
        chunks = _make_reranked_results(3)
        answer = (
            "Apple faces macroeconomic risks [Item 1A, Chunk 1].\n\n"
            "Competition remains intense."
        )
        passed, _ = _validate_answer(answer, chunks)
        assert passed is False

    def test_all_paragraphs_cited_passes_validation(self) -> None:
        chunks = _make_reranked_results(3)
        answer = (
            "Apple faces macroeconomic risks [Item 1A, Chunk 1].\n\n"
            "Competition remains intense [Item 1A, Chunk 2]."
        )
        passed, cited_ids = _validate_answer(answer, chunks)
        assert passed is True
        assert len(cited_ids) == 2

    def test_no_citations_at_all_fails_validation(self) -> None:
        chunks = _make_reranked_results(3)
        answer = "Apple generates revenue from iPhone sales and services."
        passed, _ = _validate_answer(answer, chunks)
        assert passed is False


class TestFormatCitations:
    def test_returns_one_dict_per_chunk(self) -> None:
        chunks = _make_reranked_results(3)
        citations = format_citations(chunks)
        assert len(citations) == 3

    def test_required_citation_fields_present(self) -> None:
        chunks = _make_reranked_results(1)
        citations = format_citations(chunks)
        required = {
            "chunk_id",
            "section_label",
            "item_number",
            "ticker",
            "form_type",
            "fiscal_year",
            "rerank_rank",
        }
        for citation in citations:
            missing = required - set(citation.keys())
            assert not missing, f"Citation missing fields: {missing}"

    def test_citation_values_match_chunk_metadata(self) -> None:
        chunks = _make_reranked_results(2)
        citations = format_citations(chunks)
        for chunk, citation in zip(chunks, citations, strict=True):
            assert citation["chunk_id"] == chunk["chunk_id"]
            assert citation["item_number"] == chunk["item_number"]
            assert citation["ticker"] == chunk["ticker"]
            assert citation["rerank_rank"] == str(chunk["rerank_rank"])


class TestValidateGenerator:
    def test_valid_model_passes(self) -> None:
        mock_content = MagicMock()
        mock_content.text = "ok"
        mock_message = MagicMock()
        mock_message.content = [mock_content]
        mock_client = MagicMock()
        mock_client.messages.create.return_value = mock_message
        with patch("anthropic.Anthropic", return_value=mock_client):
            assert validate_generator() is True

    def test_api_call_failure_returns_false(self) -> None:
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = RuntimeError("connection error")
        with patch("anthropic.Anthropic", return_value=mock_client):
            assert validate_generator() is False

    def test_client_init_failure_returns_false(self) -> None:
        with patch("anthropic.Anthropic", side_effect=OSError("no API key")):
            assert validate_generator() is False
