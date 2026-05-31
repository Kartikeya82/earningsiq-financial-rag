# EarningsIQ

A local RAG (Retrieval-Augmented Generation) pipeline over SEC 10-K filings. EarningsIQ ingests raw SEC filings, chunks and embeds the text, retrieves and reranks relevant passages for a query, and generates cited answers using Claude.

Built as a complete Phase 1 research project with a rigorous evaluation framework.

---

## What It Does

Ask natural language questions about SEC filings and receive answers grounded in the actual filing text, with source citations pointing to specific sections:

```
Q: What are Apple's primary business risks?

A: Apple's primary business risks include intense competition across all
   product and service categories, macroeconomic uncertainty affecting
   consumer spending, supply chain concentration in Asia, and dependence
   on a small number of key suppliers... [Item 1A, Chunk 3]

Sources:
  [1] AAPL 10-K FY2023 — Item 1A, Risk Factors (score: 0.94)
  [2] AAPL 10-K FY2023 — Item 1A, Risk Factors (score: 0.91)
```

---

## Pipeline Architecture

```
SEC EDGAR API
      │
      ▼
 Raw Filing (HTML)
      │
      ▼
 Text Extraction        ← src/extraction/extractor.py
      │
      ▼
 Chunking               ← src/chunking/chunker.py
 (800 tokens / 100 overlap)
      │
      ▼
 Embedding              ← src/embeddings/embedder.py
 (BAAI/bge-base-en-v1.5)
      │
      ▼
 ChromaDB Index         ← src/indexing/indexer.py
      │
      ▼
 ┌─────────────────────────────────────┐
 │           QUERY PIPELINE            │
 │                                     │
 │  Query → Embed → Retrieve (top-20)  │
 │       → Rerank (top-5)              │
 │       → Generate (Claude)           │
 │       → Cited Answer                │
 └─────────────────────────────────────┘
```

---

## Benchmark Results

Evaluated on 20 ground-truth queries over Apple FY2023 10-K filing:

| Stage | K | MRR | Coverage Recall@K | Precision@K | Hit Rate |
|-------|---|-----|-------------------|-------------|----------|
| Retrieval-only | 20 | **0.897** | **1.000** | 0.568 | 1.000 |
| Retrieve + Rerank | 5 | **0.817** | 0.950 | **0.700** | 0.950 |
| Delta | — | −0.080 | *(K differs)* | **+0.132** | −0.050 |

Both targets met: MRR ≥ 0.70 and Coverage Recall@20 ≥ 0.80.

See [benchmark_report.md](benchmark_report.md) for the full per-query breakdown.

---

## Project Structure

```
earningsiq/
├── src/
│   ├── ingestion/       # SEC EDGAR downloader
│   ├── extraction/      # HTML → structured text
│   ├── chunking/        # Token-aware text splitter
│   ├── embeddings/      # BGE embedding model
│   ├── indexing/        # ChromaDB indexer
│   ├── retrieval/       # Semantic search
│   ├── reranking/       # Cross-encoder reranker
│   ├── generation/      # Claude answer generator
│   ├── evaluation/      # Recall@K, MRR, Precision@K
│   └── config.py        # Central config loader
├── tests/               # 169 unit tests
├── configs/
│   ├── chunking.yaml    # Chunk size / overlap configs
│   ├── embeddings.yaml  # Embedding model configs
│   └── companies.yaml   # Company registry
├── evaluation/
│   └── queries.json     # 20 annotated ground-truth queries
├── data/
│   ├── raw/             # Downloaded SEC filings (HTML)
│   ├── processed/       # Extracted structured text
│   └── chunks/          # Tokenized chunks (JSONL)
├── run_download.py      # Phase 1: download filing
├── ingest.py            # Phase 2-4: extract, chunk
├── run_evaluation.py    # Phase 8: benchmark evaluation
├── run_end_to_end.py    # Full pipeline demo
├── benchmark_report.md  # Evaluation results
└── .env.example         # Environment variable template
```

---

## Setup

### 1. Clone and create environment

```bash
git clone https://github.com/Kartikeya82/earningsiq-financial-rag.git
cd earningsiq-financial-rag
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and fill in your values:

```
ANTHROPIC_API_KEY=your_anthropic_api_key_here
EDGAR_COMPANY=YourCompanyName
EDGAR_EMAIL=your_email@example.com
```

- **`ANTHROPIC_API_KEY`** — Required for answer generation (Phase 7+). Get it at [console.anthropic.com](https://console.anthropic.com/).
- **`EDGAR_COMPANY` / `EDGAR_EMAIL`** — Required by [SEC EDGAR terms of service](https://www.sec.gov/developer). Use a real email — requests without one may be rate-limited.

### 3. Reproduce the pipeline

The repo includes pre-processed AAPL FY2023 data in `data/`. You need to regenerate embeddings and the ChromaDB index locally (not committed — too large):

```bash
# Step 1: Embed chunks
python -c "
from src.config import EarningsIQConfig
from src.embeddings.embedder import embed_chunks
cfg = EarningsIQConfig()
embed_chunks(cfg.get_company('AAPL'), cfg.embedding_config, cfg.chunk_config)
"

# Step 2: Index into ChromaDB
python -c "
from src.config import EarningsIQConfig
from src.indexing.indexer import index_company
cfg = EarningsIQConfig()
index_company(cfg.get_company('AAPL'), cfg.embedding_config, cfg.chunk_config)
"

# Step 3: Run the full pipeline demo
python run_end_to_end.py

# Step 4: Run the evaluation benchmark
python run_evaluation.py
```

---

## Running Tests

All 169 tests must pass. The full quality gate:

```bash
black --check src/ tests/    # formatting
ruff check src/ tests/       # linting
mypy src/                    # type checking
pytest tests/ -v             # unit tests
```

---

## Downloading a New Filing

```bash
python run_download.py --ticker MSFT --form 10-K --year 2023
python ingest.py --ticker MSFT --form 10-K --year 2023
```

---

## Evaluation Metrics

EarningsIQ uses item-level ground truth for retrieval evaluation:

| Metric | Description |
|--------|-------------|
| **Coverage Recall@K** | Fraction of relevant SEC sections with ≥1 chunk in top-K |
| **Precision@K** | Fraction of top-K chunks from relevant sections |
| **MRR** | Mean Reciprocal Rank — position of first relevant chunk |
| **Hit Rate@K** | Binary — did any relevant chunk appear in top-K? |

See [`src/evaluation/evaluator.py`](src/evaluation/evaluator.py) for implementation and the docstring for a full learning section on RAG evaluation methodology.

---

## Key Dependencies

| Package | Purpose |
|---------|---------|
| `anthropic` | Claude API for answer generation |
| `chromadb` | Local vector database |
| `sentence-transformers` | BGE embedding model + cross-encoder reranker |
| `langchain-text-splitters` | Token-aware chunking |
| `sec-edgar-downloader` | SEC EDGAR filing download |
| `python-dotenv` | `.env` loading |

See [`requirements.txt`](requirements.txt) for pinned versions.

---

## Phase 1 Scope

This repository covers Phase 1 only:

- SEC Filing Collection
- PDF/HTML Parsing
- Chunking
- Embeddings
- ChromaDB
- Retrieval
- Reranking
- Answer Generation with Citations
- Evaluation Framework

Out of scope for Phase 1: React frontend, FastAPI backend, PostgreSQL, authentication, Docker, cloud deployment.

---

## License

MIT
