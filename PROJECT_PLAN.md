# EarningsIQ Phase 1 - Project Plan

Status: In Progress
Last Updated: 2026-05-31

---

## Overview

A RAG (Retrieval-Augmented Generation) system over SEC filings that delivers cited, accurate answers to financial queries with measurable retrieval quality.

---

## Phases

### Phase 0 — Planning and Architecture

Status: Complete

Deliverables:
- Architecture decisions finalized
- Tech stack selected and documented
- Directory structure defined
- Risk analysis complete
- Dependency list approved
- Quality tooling selected (Ruff, Black, MyPy, Pytest, Pre-commit)
- Verification gate defined: all four quality commands must pass before task completion

Key Decisions Required:
- Filing source (SEC EDGAR API vs. manual download)
- PDF extraction library
- Embedding model (local vs. API)
- Reranker selection
- LLM for answer generation

---

### Phase 1 — Data Collection, Extraction, and Chunking

Status: Complete (Data Collection, Extraction, and Chunking all complete — Session 012)

Scope:
- Project setup: pyproject.toml, .pre-commit-config.yaml, requirements.txt
- Configuration system: companies.yaml, chunking.yaml, embeddings.yaml
- Company-agnostic ingestion pipeline: download → extract → chunk
- Validate AAPL FY2023 10-K end-to-end before scaling

Completed:
- All 22 project files created and verified (Session 007)
- src/config.py — Config, CompanyConfig, ChunkConfig, EmbeddingConfig (Session 008)
- src/ingestion/downloader.py — download_filing(), validate_download() (Session 008)
- src/extraction/extractor.py — extract_text(), validate_extraction(), HTML and PDF paths (Session 010)
- AAPL FY2023 10-K extracted: 24 blocks, 210,157 chars, validate_extraction=True
- All quality checks passing: ruff, black, mypy (0 errors), pytest (52 tests)

Remaining:
- None — chunking completed in Session 012 (Phase 3)

Deliverables:
- Working ingest pipeline producing chunk JSONL with full metadata
- All quality checks passing: black, ruff, mypy, pytest
- AAPL FY2023 10-K: ~260 chunks at cs800_co100 generated and validated

---

### Phase 2 — PDF Processing

Status: Complete (implemented as PDF path within extractor.py — Session 010)

Scope:
- Extract text from SEC filing PDFs
- Handle multi-column layouts, tables, footnotes
- Preserve section structure where possible
- Handle extraction failures gracefully

Implementation:
- PDF path in src/extraction/extractor.py: pdfplumber (primary) + PyMuPDF fallback
- Fallback triggers when a page yields < 50 chars (scan-heavy or complex layout)
- Per-page extraction_method_page metadata recorded
- Same extracted.json schema as HTML path (page-level blocks instead of section-level)

Deliverables:
- Text extraction pipeline           Complete (extractor.py _extract_pdf())
- Extraction quality checks          Complete (validate_extraction())
- Processed text storage             Complete (data/processed/{ticker}/{form_type}/{fiscal_year}/extracted.json)

---

### Phase 3 — Chunking

Status: Complete (Session 012 — 2026-05-30)

Design Review Completed: 2026-05-30 (Session 011)

## Approved Architecture

Strategy:         Per-block chunking — section boundaries are never crossed
                  Each block from extracted.json is split independently.
                  A chunk never spans two different named sections.
Splitter:         langchain RecursiveCharacterTextSplitter (already in requirements.txt)
Separators:       ["\n\n", "\n", ". ", " "] — paragraph → line → sentence → word boundary
Config default:   cs800_co100 — chunk_size=800, chunk_overlap=100 (12.5% overlap)
Phase 8 eval:     4 configs compared — cs256/32, cs512/64, cs800/100, cs1024/128
Output format:    JSONL — one JSON object per line
Output path:      data/chunks/{ticker}/{form_type}/{fiscal_year}/chunks_cs{size}_co{overlap}.jsonl

Chunk ID scheme:  {ticker}_{form_type}_{fiscal_year}_{block_index}_{chunk_index}
Example:          AAPL_10-K_FY2023_2_15
Properties:       Globally unique, deterministic, human-readable, ChromaDB document ID safe

Per-chunk metadata (all fields required):
  chunk_id        Unique identifier — used as ChromaDB document ID
  ticker          Company ticker symbol
  cik             SEC CIK number
  company_name    Full company name
  form_type       10-K, 10-Q, etc.
  fiscal_year     FY2023 etc.
  accession_number  SEC filing accession number
  block_index     Source block index in extracted.json
  section_label   Human-readable section name (normalized — no \xa0)
  item_number     "1", "1A", "7", "8", etc. (null for cover block)
  item_suffix     "A", "B", etc. (null when no letter suffix)
  chunk_index     0-based position within block
  text            Chunk text content
  char_count      Length of text in characters
  chunked_at      ISO timestamp of chunking run

Expected output for AAPL FY2023 10-K at cs800_co100:
  ~260 chunks total
  Item 1A Risk Factors:      ~85 chunks (67K chars source)
  Item 8 Financial Stmts:    ~87 chunks (70K chars source)
  Item 7 MD&A:               ~21 chunks (16K chars source)
  Cover + small items:       ~67 chunks

## Prerequisite Task (do before chunker.py)

Normalize \xa0 (non-breaking space U+00A0) in extractor.py:
  File:    src/extraction/extractor.py
  Change:  In _build_section_blocks(), when setting current_label, replace \xa0 with space
           and collapse multi-space runs to a single space
  Why:     iXBRL filings use &nbsp; in header elements; Python str.strip() does not strip \xa0;
           without fix, section_labels like "Item 1A.\xa0\xa0\xa0\xa0Risk Factors" propagate
           into all chunk metadata and become visible in Phase 7 answer generation citations
  Impact:  Cosmetic only (no effect on chunking/embeddings/retrieval) but fix before generation
  After:   Delete data/processed/AAPL/10-K/FY2023/extracted.json and re-run extract_text()
           Re-run full verification gate (ruff/black/mypy/pytest) before proceeding

## Implementation Checklist

  src/extraction/extractor.py:
  [ ] Normalize \xa0 in _build_section_blocks() when setting current_label
  [ ] Re-run verification gate — all four commands pass
  [ ] Delete and regenerate extracted.json

  src/chunking/chunker.py:
  [ ] chunk_text(extracted_path, company, chunk_config, chunks_root) -> Path
  [ ] validate_chunks(chunks_path) -> bool

  tests/test_chunker.py:
  [ ] TestChunkText.test_chunk_count_in_expected_range
  [ ] TestChunkText.test_all_chunks_have_required_metadata
  [ ] TestChunkText.test_chunk_ids_are_unique
  [ ] TestChunkText.test_output_is_valid_jsonl
  [ ] TestChunkText.test_different_chunk_configs_produce_different_counts
  [ ] TestChunkText.test_chunk_text_is_idempotent
  [ ] TestValidateChunks.test_valid_chunks_pass
  [ ] TestValidateChunks.test_empty_chunk_fails
  [ ] TestValidateChunks.test_missing_metadata_field_fails

  Smoke test:
  [ ] chunk_text() on AAPL FY2023 extracted.json — chunk count >= 200
  [ ] validate_chunks() returns True

## Completion Criteria

All four verification commands must pass with zero errors:
  ruff check .
  black --check .
  mypy src/
  pytest -v

Smoke test sanity check:
  Chunk count >= 200 at cs800_co100 (expected ~260)
  validate_chunks() returns True
  All chunk_ids unique
  No chunk with empty text

## Generated Artifacts (not git-tracked)

  data/processed/AAPL/10-K/FY2023/extracted.json  (regenerated after normalization fix)
  data/chunks/AAPL/10-K/FY2023/chunks_cs800_co100.jsonl  (created by chunk_text())

## Rollback Notes

  extractor.py normalization fix:
    git checkout src/extraction/extractor.py to revert
    Re-use existing extracted.json if it was not yet deleted

  chunker.py:
    Reset to raise NotImplementedError
    Delete any partial data/chunks/AAPL/ files
    No downstream artifacts affected (embedder not yet built; no ChromaDB data yet)

---

### Phase 4 — Embeddings and Indexing

Status: Complete (Session 013 — 2026-05-31)

Scope:
- Select and apply embedding model
- Generate embeddings for all chunks
- Index into ChromaDB
- Verify index integrity

Implementation:
- src/embeddings/embedder.py: embed_chunks() + validate_embeddings()
  BAAI/bge-base-en-v1.5 via sentence-transformers; passage_instruction prefix;
  batch_size=32; normalized embeddings; idempotent JSONL output (17 fields)
- src/indexing/indexer.py: index_embeddings() + validate_index() + get_or_create_collection()
  PersistentClient; cosine distance; upsert batches of 100; None→"" metadata coercion
- Output path: data/embeddings/{ticker}/{form_type}/{fiscal_year}/embeddings_{model}_cs{size}_co{overlap}.jsonl
- Collection name: earningsiq_{model_name}_cs{chunk_size}_co{overlap}

Smoke test (AAPL FY2023 10-K at cs800_co100 / bge-base):
  378 embeddings generated; dim=768; validate_embeddings=True
  378 documents indexed; collection earningsiq_bge-base_cs800_co100; validate_index=True

Deliverables:
- Embedding pipeline                  Complete (embedder.py)
- ChromaDB collection                 Complete (indexer.py, data/chroma/)
- Index verification                  Complete (validate_index())

---

### Phase 5 — Retrieval

Status: Complete (Session 014 — 2026-05-31)

Implementation:
- src/retrieval/retriever.py: retrieve_chunks() + validate_retriever() + RetrievalResult TypedDict
  Lazy SentenceTransformer import; query_instruction prefix; n_results clamped to collection.count();
  _build_where() direct-key for single filter, $and list for two or more; score = 1.0 - cosine distance
- Output: list[RetrievalResult] sorted descending by score, ranked 1…N
- Metadata filters: ticker (always applied), form_type, fiscal_year (optional)
- Default top_k=20 pre-reranking; caller reduces post-reranking in Phase 6

Deliverables:
- Retrieval module                  Complete (retriever.py)
- RetrievalResult schema            Complete (TypedDict, 12 fields)
- Validation                        Complete (validate_retriever())
- Baseline Recall@K and MRR metrics Not Started — Phase 8 evaluation

---

### Phase 6 — Reranking

Status: Complete (Session 016 — 2026-06-01)

Implementation:
- src/reranking/reranker.py: rerank_results() + validate_reranker() + RerankedResult TypedDict
  cross-encoder/ms-marco-MiniLM-L-6-v2 via sentence-transformers; lazy CrossEncoder import;
  single batched predict() over all (query, text) pairs; sort descending by rerank_score;
  top_n=5 default; all RetrievalResult metadata preserved (score→retrieval_score, rank→retrieval_rank)
- Scores are cross-encoder logits (unbounded) — not probabilities; documented in module docstring
- Before/after quality comparison deferred to Phase 8 evaluation (Recall@K, MRR delta)

Deliverables:
- Reranking module                  Complete (reranker.py)
- RerankedResult schema             Complete (TypedDict, 14 fields)
- Validation                        Complete (validate_reranker())
- Before/after metrics comparison   Not Started — Phase 8 evaluation

---

### Phase 7 — Answer Generation

Status: Complete and Verified (Sessions 017–019 — 2026-06-01)

Implementation:
- src/generation/generator.py: generate_answer() + validate_generator() + AnswerResult TypedDict
  claude-sonnet-4-6 via lazy anthropic import; temperature=0.0; max_tokens=1024; max_chunks=5
  _build_context(): dedup by chunk_id, max_chunks cap, max_context_tokens=3000 budget, [Chunk N] labels
  _build_prompt(): _SYSTEM_PROMPT (7 grounding rules) + user_prompt with context block
  _validate_answer(): FALLBACK_RESPONSE exempt; paragraph density check (Mod 2 — every paragraph
  must have ≥1 citation); chunk N range check; item_number match check (case-insensitive)
  format_citations(): 7-field dicts per context chunk
  Modification 1: validation failure returns FALLBACK_RESPONSE — raw Claude response never returned
  Modification 2: every paragraph must contain at least one [Item X, Chunk N] citation
- AnswerResult TypedDict: answer, citations, confidence, question, chunks_used, generated_at, validation_passed
- Confidence policy: high (≥3 chunks, validation passed), medium (1-2 chunks), low (any failure)
- FALLBACK_RESPONSE constant: "Information not found in provided filing context."

End-to-End Verification — Run 1 (Session 018 — 2026-06-01, pre-hardening):
- Component validation: Retriever OK, Reranker OK, Generator OK
- Negative questions (3/3): GROUNDED_ABSTENTION — no hallucination confirmed
- Positive questions (0/5): VALIDATION_FAILURE — Modification 2 paragraph check caught preamble
- Root cause: Claude wrote intro sentences/headers without citations before cited content

Prompt Hardening (Session 019 — 2026-06-01):
- Added Rule 8: no markdown headers, bullets, lists, titles, or formatting
- Added Rule 9: begin with cited factual claim; explicitly listed prohibited openings
- 1 new test: test_system_prompt_contains_rules_8_and_9

End-to-End Verification — Run 2 (Session 019 — 2026-06-01, post-hardening):
- Positive questions (5/5): CITED_ANSWER — confidence=high, all citations validated
- Negative questions (3/3): GROUNDED_ABSTENTION — confidence=low, validation_passed=True
- Validation failures: 0
- Validation success rate: 100.0%
- Pipeline READY for Phase 8

Deliverables:
- Answer generation pipeline     Complete (generator.py)
- AnswerResult schema            Complete (TypedDict, 7 fields)
- Citation formatting            Complete (format_citations())
- Hallucination safeguards       Complete (Modifications 1 and 2)
- Grounded abstention handling   Complete (Session 018 — confidence=low, citations=[])
- Validation                     Complete (validate_generator())
- End-to-end verification script Complete (run_end_to_end.py)
- Prompt hardening (Rules 8+9)   Complete (Session 019)

---

### Phase 8 — Evaluation Framework

Status: Complete (Session 020 — 2026-06-01)

Implementation:
- evaluation/queries.json: 20 ground-truth queries across Items 1, 1A, 7, 7A, 8 (item-level GT)
- src/evaluation/evaluator.py: EvalQuery/EvalResult/EvalReport/ComparisonReport TypedDicts;
  _coverage_recall_at_k (section-coverage recall), _precision_at_k, _reciprocal_rank, _first_relevant_rank;
  evaluate_retrieval() / evaluate_reranking() with Callable protocol; build_report(); compare_stages();
  load_queries() with field validation
- tests/test_evaluator.py: 35 unit tests, all pure (no pipeline calls for metric functions)
- run_evaluation.py: CLI runner with partial()-bound pipeline callables; benchmark_report.md generation

Benchmark Results (2026-06-01, AAPL FY2023 10-K, 20 queries):

  Stage              K    MRR    Recall   Precision   Hit Rate
  Retrieval-only    20   0.897   1.000     0.568       1.000
  Retrieve+Rerank    5   0.817   0.950     0.700       0.950

  MRR delta (reranking vs retrieval): -0.080
  Precision delta (reranking vs retrieval): +0.132

  Target MRR >= 0.70 (post-rerank): MET (0.817)
  Target Recall@20 >= 0.80 (retrieval): MET (1.000)

  q020 (Item 7A interest rate risk): passed retrieval (rank 10), failed reranking (not in top-5)
  All other 19 queries: passed both stages

Deliverables:
- Evaluation dataset (queries.json)           Complete (20 annotated queries)
- Coverage Recall@K, Precision@K, MRR        Complete (evaluator.py)
- Before/after reranking comparison           Complete (compare_stages())
- Evaluation runner                           Complete (run_evaluation.py)
- Benchmark report                            Complete (benchmark_report.md)

---

## Architecture Decisions Log

| Component | Decision | Status | Reason |
|-----------|----------|--------|--------|
| Vector DB | ChromaDB (persistent, unified collection) | Approved | Lightweight, local; company as metadata filter |
| Filing Source | sec-edgar-downloader | Approved | Wraps EDGAR API, reproducible, no auth |
| PDF Library | pdfplumber + PyMuPDF fallback | Approved | Layout + table handling; fallback maximizes coverage |
| Embedding Model | BAAI/bge-base-en-v1.5 (primary), bge-small (dev) | Approved | Top MTEB retrieval; configurable via YAML |
| Chunking | langchain-text-splitters, experimental params via YAML | Approved | RecursiveCharacterTextSplitter; 4 configs for Phase 8 eval |
| Chunking strategy | Per-block (never cross section boundaries) | Approved | Preserves citation accuracy; section_label always correct per chunk |
| Chunk ID scheme | {ticker}_{form_type}_{fiscal_year}_{block_index}_{chunk_index} | Approved | Globally unique, deterministic, human-readable, ChromaDB-safe |
| \xa0 normalization | Normalize in extractor.py _build_section_blocks() | Approved | Fix at source; affects section_label display in citations |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 | Approved | Standard cross-encoder; same library as embeddings |
| LLM | Provider-agnostic; claude-sonnet-4-6 via Anthropic in Phase 7 | Approved | LLM_PROVIDER env var; generator.py interface |
| Evaluation | Custom Recall@K/MRR/Precision@K + RAGAS at milestones | Approved | Deterministic metrics daily; LLM-judge at checkpoints |
| Linter | Ruff | Approved | Replaces flake8 + isort; fast |
| Formatter | Black | Approved | Zero-config; enforced via pre-commit |
| Type checker | MyPy | Approved | Validates config objects and metadata schemas |
| Test runner | Pytest | Approved | Configured in pyproject.toml |
| Commit hooks | Pre-commit | Approved | Blocks non-compliant commits |

---

## Risks

| Risk | Severity | Mitigation |
|------|----------|------------|
| SEC filing format inconsistencies | High | Test across multiple filings early |
| Poor chunking reducing retrieval quality | High | Evaluate chunking before proceeding |
| Embedding model selection impacting performance | Medium | Benchmark multiple options in Phase 0 |
| Evaluation dataset creation effort | Medium | Start small, expand incrementally |
| LLM API costs during development | Low | Use small batches during testing |

---

## Success Metrics

| Metric | Target | Current |
|--------|--------|---------|
| Documents Indexed | ≥ 5 filings | 1 (AAPL FY2023 10-K) |
| Chunks Generated | TBD | 378 (AAPL FY2023 cs800_co100) |
| Coverage Recall@20 | ≥ 0.80 | **1.000** (retrieval) |
| MRR (post-rerank) | ≥ 0.70 | **0.817** (reranking) |
| Reranking improvement | Measurable delta | Precision +13.2%; MRR -8.0% (retrieval was near-optimal) |
