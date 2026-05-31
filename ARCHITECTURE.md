# EarningsIQ Phase 1 - Architecture Report

Status: Approved and Active
Last Updated: 2026-05-31

---

## System Overview

EarningsIQ Phase 1 is a local RAG pipeline over SEC filings. The system ingests raw filing PDFs, extracts and chunks text, embeds and indexes chunks into a vector store, retrieves and reranks relevant passages for a user query, and generates a cited answer via LLM.

No cloud infrastructure, databases, or web services are involved in Phase 1.

---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         INGESTION PIPELINE                          │
│                                                                     │
│  SEC EDGAR API  →  Raw PDFs  →  Extracted Text  →  Chunks  →  Embeddings  →  ChromaDB  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                          QUERY PIPELINE                             │
│                                                                     │
│  User Query  →  Query Embedding  →  ChromaDB Retrieval (top-20)     │
│                    →  Cross-Encoder Reranking (top-5)               │
│                    →  Context Assembly                              │
│                    →  Claude LLM  →  Cited Answer                  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                       EVALUATION PIPELINE                           │
│                                                                     │
│  Eval Queries  →  Query Pipeline  →  Retrieved Chunks               │
│                    →  Recall@K, MRR, Precision@K (deterministic)   │
│                    →  Answer Faithfulness (RAGAS, at milestones)    │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Pipeline Stage Mapping

Following the canonical acquire → prepare → process → parse → render model:

| Pipeline Stage | EarningsIQ Stage | Deterministic? |
|----------------|-----------------|---------------|
| Acquire | SEC EDGAR download | Yes |
| Prepare | PDF extraction + chunking | Yes |
| Process | Embedding generation + ChromaDB indexing | Yes (deterministic given fixed model) |
| Process | LLM answer generation | No |
| Parse | Citation extraction + structured output | Yes |
| Render | Answer + source display | Yes |

---

## Directory Structure

```
earningsiq/
├── data/
│   ├── raw/                    # Downloaded PDFs — data/raw/{ticker}/{form_type}/
│   ├── processed/              # Extracted text — data/processed/{ticker}/{form_type}/{filing_id}.json
│   └── chunks/                 # Chunked JSONL — data/chunks/{ticker}/{form_type}/{filing_id}.jsonl
├── src/
│   ├── ingestion/
│   │   └── downloader.py       # SEC EDGAR download script
│   ├── extraction/
│   │   └── extractor.py        # PDF → text extraction (pdfplumber + PyMuPDF fallback)
│   ├── chunking/
│   │   └── chunker.py          # Text → chunks with metadata
│   ├── embeddings/
│   │   └── embedder.py         # Chunks → embeddings via sentence-transformers
│   ├── indexing/
│   │   └── indexer.py          # Embeddings → ChromaDB
│   ├── retrieval/
│   │   └── retriever.py        # Query → top-K chunks from ChromaDB
│   ├── reranking/
│   │   └── reranker.py         # top-K chunks → reranked top-N via cross-encoder
│   ├── generation/
│   │   └── generator.py        # Chunks + query → cited answer via Claude API
│   └── evaluation/
│       ├── evaluator.py        # Runs Recall@K, MRR, Precision@K
│       └── ragas_eval.py       # RAGAS answer quality (milestone-only)
├── evaluation/
│   ├── queries.json            # Eval dataset: question + expected source chunks
│   └── results/                # Timestamped benchmark run outputs
├── tests/
│   ├── test_extraction.py
│   ├── test_chunking.py
│   ├── test_retrieval.py
│   └── test_reranking.py
├── notebooks/                  # Exploratory analysis, not part of pipeline
├── requirements.txt
├── .env.example
├── ARCHITECTURE.md
├── CLAUDE.md
├── PROJECT_PLAN.md
└── SESSION.md
```

### File System as State Machine

Each filing follows this state progression tracked by file existence:

```
data/raw/{ticker}/{form}/{id}.pdf          → download complete
data/processed/{ticker}/{form}/{id}.json  → extraction complete
data/chunks/{ticker}/{form}/{id}.jsonl    → chunking complete
ChromaDB collection entry                  → indexing complete
```

Re-running any stage: delete its output file and downstream files. This enables isolated re-execution without full pipeline reruns.

---

## Technology Decisions

### 1. SEC Filing Acquisition — `sec-edgar-downloader`

**Decision:** `sec-edgar-downloader` Python library

**Why:**
- Wraps SEC EDGAR EFTS API cleanly; no authentication required (public data)
- Filter by ticker symbol, CIK, form type (10-K, 10-Q), and date range
- Downloads directly to local filesystem with predictable naming
- Well-maintained, ~3k GitHub stars, used in academic and industry RAG projects
- Reproducible: same parameters produce the same file set

**Alternatives considered:**

| Alternative | Reason Rejected |
|-------------|-----------------|
| Manual browser download | Not reproducible, does not scale |
| `edgar` library | Less maintained, fewer filter options |
| SEC EDGAR full-text search API (raw) | More code, no benefit over the wrapper |

**Starting scope:** 5 companies × 2 years × 10-K filings = 10 documents for Phase 1 baseline.

---

### 2. PDF Extraction — `pdfplumber` + `PyMuPDF` fallback

**Decision:** `pdfplumber` as primary extractor, `PyMuPDF` (fitz) as fallback

**Why:**
- `pdfplumber` preserves page structure, handles multi-column layout, and extracts tables as structured objects — important for SEC financial statements
- Returns page number and bounding box metadata needed for citation accuracy
- `PyMuPDF` is 3-5x faster and handles some PDF variants that pdfplumber struggles with (malformed xref tables, certain compression types)
- Two-library strategy maximizes extraction success rate across the diverse SEC filing corpus
- Both are pure-Python with no external binary dependencies

**Scan detection:** Filings with no extractable text (image-based scans) will be flagged and skipped in Phase 1. OCR is out of scope.

**Alternatives considered:**

| Alternative | Reason Rejected |
|-------------|-----------------|
| `PyPDF2` | Older, weaker table handling, less maintained |
| `camelot` | Excellent tables but requires Ghostscript binary — adds system dependency |
| `pdfminer.six` | Lower-level API, more boilerplate, similar output to pdfplumber |
| AWS Textract | Cloud service — out of scope |

---

### 3. Chunking — Custom implementation using `langchain-text-splitters`

**Decision:** `langchain-text-splitters` (standalone package) with custom metadata schema

**Why:**
- `langchain-text-splitters` is a lightweight, standalone package (~50KB) — NOT the full LangChain framework
- Provides `RecursiveCharacterTextSplitter`: splits on paragraph → sentence → word boundaries in order, avoiding mid-sentence cuts
- Well-tested, configurable chunk size and overlap
- Adding custom metadata (company, filing_type, period, section, page, chunk_id, char_start) does not require framework changes — wrap the splitter output

**Chunk parameters (proposed, subject to tuning):**

| Parameter | Value | Reason |
|-----------|-------|--------|
| Chunk size | 800 tokens | Balance between context richness and retrieval precision |
| Overlap | 100 tokens (12.5%) | Prevent context loss at chunk boundaries |
| Separators | `\n\n`, `\n`, `. `, ` ` | SEC filings are paragraph-heavy |

**Metadata schema per chunk:**

```json
{
  "chunk_id": "AAPL_10K_2023_00142",
  "company": "AAPL",
  "filing_type": "10-K",
  "period": "2023-09-30",
  "section": "Item 7 - MD&A",
  "page": 42,
  "char_start": 18420,
  "text": "..."
}
```

**Alternatives considered:**

| Alternative | Reason Rejected |
|-------------|-----------------|
| Full LangChain | Massive dependency for a simple splitter |
| Custom from scratch | Reinventing tested logic — no quality benefit |
| Fixed-size character splits | Cuts mid-sentence, degrades retrieval quality |
| Semantic chunking | Complex, requires embedding pass before indexing, overkill for Phase 1 |

---

### 4. Embeddings — `sentence-transformers` with `BAAI/bge-small-en-v1.5`

**Decision:** `sentence-transformers` library, `BAAI/bge-base-en-v1.5` model (primary), `BAAI/bge-small-en-v1.5` (fast-dev fallback)

**Why:**
- Local embedding — no API cost, fully reproducible, works offline
- `BAAI/bge-base-en-v1.5` ranks in the top tier on MTEB retrieval benchmark; ~2pt improvement over bge-small
- 768-dimension vectors, ~440MB model; CUDA GPU acceleration available when hardware supports it
- BGE models use instruction prefixes ("Represent this passage for retrieval:") which improve retrieval quality
- Same library used for reranking — no additional dependency

**Development tier:** `BAAI/bge-small-en-v1.5` (384-dim, ~130MB) available as fast-dev fallback via EMBEDDING_MODEL env var. bge-base is the default for all quality benchmarks.

**Alternatives considered:**

| Alternative | Reason Rejected |
|-------------|-----------------|
| OpenAI text-embedding-3-small | API cost per embedding, not reproducible offline, external dependency |
| Cohere Embed | Same issues as OpenAI |
| `all-MiniLM-L6-v2` | Slightly lower MTEB scores; kept as development-tier option |
| `BAAI/bge-large-en-v1.5` | 3x larger than bge-base, marginal improvement, overkill for Phase 1 |

---

### 5. Vector Database — ChromaDB (Pre-Approved)

**Decision:** ChromaDB — persistent mode, single unified collection

**Configuration:**
- Persistent storage at `data/chroma/` — not in-memory
- Cosine similarity metric
- Single unified collection with metadata filtering by company/filing_type/period
- Batch upsert to handle re-indexing without duplicates

**Why unified collection:** Metadata filtering at query time is more flexible than separate collections per company. Allows cross-company queries ("compare Apple and Microsoft revenue risk disclosures").

---

### 6. Retrieval — ChromaDB semantic search with metadata pre-filtering

**Decision:** ChromaDB `collection.query()` with metadata `where` filters

**Strategy:**
- Retrieve top-20 candidates (before reranking)
- Optional metadata filters: company, filing_type, date range
- Query embedding uses the same BGE model as indexing (critical — must match)
- No additional library required

**Why top-20:** Reranker needs a larger candidate pool to demonstrate quality improvement. Retrieving 5 and reranking 5 does not show meaningful delta.

---

### 7. Reranking — `cross-encoder/ms-marco-MiniLM-L-6-v2`

**Decision:** Cross-encoder reranker via `sentence-transformers`

**Why:**
- Cross-encoders score (query, document) pairs jointly — captures semantic overlap that bi-encoder cosine similarity misses
- `ms-marco-MiniLM-L-6-v2` is the standard benchmark cross-encoder, fast and well-documented
- Same `sentence-transformers` library as embeddings — zero new dependencies
- Rerank top-20 → top-5 for context assembly

**Expected improvement:** Reranking typically improves Recall@5 by 10-20% over raw vector retrieval on domain-specific corpora.

**Upgrade path:** `BAAI/bge-reranker-base` shows stronger domain-specific performance. Can be swapped without pipeline changes.

**Alternatives considered:**

| Alternative | Reason Rejected |
|-------------|-----------------|
| Cohere Rerank API | External API, adds cost and latency |
| `BAAI/bge-reranker-base` | Heavier model; kept as upgrade option |
| No reranking | Misses a core project success criterion |

---

### 8. LLM — Claude claude-sonnet-4-6 via Anthropic API

**Decision:** `claude-sonnet-4-6` via `anthropic` Python SDK

**Why:**
- Claude Sonnet 4.6 is the current model available in this environment
- Excellent instruction following and citation accuracy
- Prompt caching support — reduces cost for repeated context during development
- Clean Python SDK with no extra framework overhead

**Prompt caching strategy:** The system prompt + retrieved context are the cache prefix. Only the user query varies per call, keeping 80%+ of tokens in cache during development iterations.

**LLM interface:** Wrapped behind a thin `generator.py` interface so the model can be swapped (e.g., to GPT-4o or a local Ollama model) without touching pipeline logic.

**Alternatives considered:**

| Alternative | Reason Rejected |
|-------------|-----------------|
| GPT-4o | Comparable quality; Claude preferred as current environment model |
| Local Llama 3 via Ollama | No API cost but quality gap on complex financial reasoning and citation accuracy |
| Gemini 1.5 Pro | Comparable; no advantage in this context |

---

### 9. Evaluation — Custom metrics + RAGAS at milestones

**Decision:** Custom Recall@K / MRR / Precision@K (always) + RAGAS (milestone-only)

**Why split:**
- Deterministic metrics (Recall@K, MRR) run on every eval cycle — fast, no LLM cost
- RAGAS (answer faithfulness, contextual relevancy) uses an LLM as judge — accurate but costs money; run only at phase completion milestones
- This gives daily feedback cheaply and deep quality checks sparingly

**Evaluation dataset plan:** 30 manually curated query/expected-source pairs across 5 companies, covering:
- Revenue and earnings figures (quantitative)
- Risk factor identification (qualitative)
- Management commentary (interpretive)
- Year-over-year comparisons (multi-chunk)

**Metrics targets:**

| Metric | Baseline Target | Post-Reranking Target |
|--------|----------------|----------------------|
| Recall@10 | ≥ 0.70 | — |
| Recall@5 | ≥ 0.60 | ≥ 0.75 |
| MRR | ≥ 0.60 | ≥ 0.75 |
| Precision@5 | ≥ 0.50 | ≥ 0.65 |

**Alternatives considered:**

| Alternative | Reason Rejected |
|-------------|-----------------|
| RAGAS only | LLM-judge cost is too high for daily iteration |
| No evaluation | Violates success criteria |
| TruLens | Additional framework; RAGAS is lighter and sufficient |

---

## Risk Register

| # | Risk | Severity | Probability | Mitigation |
|---|------|----------|-------------|------------|
| R1 | Scan-based PDFs (image-only, no text layer) | High | Medium | Detect early using character count heuristic; skip and log in Phase 1; OCR deferred to future phase |
| R2 | SEC filing format inconsistencies (era differences, XBRL vs legacy) | High | High | Test extraction on 5+ filings from different companies and years before building pipeline |
| R3 | Poor chunking degrading retrieval quality | High | Medium | Evaluate chunking with retrieval metrics before proceeding to embedding; tune parameters |
| R4 | Embedding model underperforming on financial terminology | Medium | Medium | Benchmark BGE vs MiniLM on eval set; upgrade path to domain-fine-tuned model if needed |
| R5 | Evaluation dataset not representative of real queries | Medium | Medium | Include quantitative, qualitative, interpretive, and cross-chunk query types |
| R6 | Claude API costs accumulating during iterative development | Low | High | Enable prompt caching from day 1; use small eval batches (5 queries) during development |
| R7 | ChromaDB collection corruption on partial re-index | Low | Low | Use upsert-by-id pattern; test re-indexing from scratch in Phase 4 |

---

## Phase Effort Estimates

| Phase | Description | Estimate | Risk Factor |
|-------|-------------|----------|-------------|
| Phase 0 | Planning and Architecture | 1 day | Low — nearly complete |
| Phase 1 | Data Collection (download 10 filings) | 0.5 day | Low |
| Phase 2 | PDF Processing (extraction pipeline) | 1.5 days | High — format variance is the top risk |
| Phase 3 | Chunking pipeline + metadata schema | 0.5–1 day | Medium |
| Phase 4 | Embeddings + ChromaDB indexing | 0.5 day | Low |
| Phase 5 | Retrieval module + baseline metrics | 0.5–1 day | Low |
| Phase 6 | Reranking + before/after comparison | 0.5–1 day | Low |
| Phase 7 | Answer generation + citations | 0.5–1 day | Low |
| Phase 8 | Evaluation framework + benchmark report | 1.5–2 days | Medium |
| **Total** | | **7–10 days** | |

Phase 2 is the highest-variance estimate. If SEC filing PDFs are well-behaved text PDFs, it completes in 1 day. If format issues are severe, it could stretch to 2+ days.

---

## Dependency List (Proposed)

```
# SEC Filing Acquisition
sec-edgar-downloader

# PDF Extraction
pdfplumber
PyMuPDF

# Chunking
langchain-text-splitters

# Embeddings + Reranking
sentence-transformers
torch  (CPU only for Phase 1)

# Vector Database
chromadb

# LLM
anthropic

# Evaluation
ragas
datasets  (RAGAS dependency)

# Utilities
python-dotenv
tqdm
```

No web framework, no database beyond ChromaDB, no deployment tooling.

---

## Key Architectural Constraints

1. **Local-first**: All processing runs on local machine. No cloud calls except Claude API and initial EDGAR download.
2. **File system as state**: Pipeline progress tracked by file existence — enables partial re-runs.
3. **Model-agnostic LLM interface**: `generator.py` wraps Claude; swappable without pipeline changes.
4. **Metadata-rich chunks**: Every chunk carries full provenance (company, period, section, page) — enables accurate citations.
5. **Reranking is non-optional**: It is a stated success criterion. Pipeline design assumes retrieval → reranking → context assembly flow.
6. **Evaluation runs before and after reranking**: Metrics must be measured at both stages to demonstrate improvement.
