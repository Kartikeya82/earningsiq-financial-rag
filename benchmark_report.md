# EarningsIQ Phase 1 — Benchmark Report

**Generated:** 2026-05-31 20:51 UTC  
**Filing:** AAPL FY2023 10-K  
**Evaluation Queries:** 20  

---

## Evaluation Configuration

| Parameter | Value |
|-----------|-------|
| Embedding Model | bge-base (BAAI/bge-base-en-v1.5) |
| Chunk Configuration | cs800_co100 (cs800_co100) |
| ChromaDB Collection | earningsiq_bge-base_cs800_co100 |
| Documents Indexed | 378 |
| Retrieval K | 20 |
| Reranking K | 5 |
| Evaluation Queries | 20 |

---

## Summary Results

| Metric | Retrieval (K=20) | Reranking (K=5) | Delta |
|--------|-----------------|-----------------|-------|
| MRR | 0.897 | 0.817 | -0.080 |
| Mean Precision@K | 0.568 | 0.700 | +0.132 |
| Coverage Recall@K | 1.000 | 0.950 | *(K differs)* |
| Hit Rate@K | 1.000 | 0.950 | -0.050 |

> **Recall note:** Recall measured at K=20 (retrieval) vs K=5 (reranking) — a decrease is expected as K shrinks from 20 to 5.

---

## Retrieval-Only Metrics (K=20)

Embedding model: **bge-base (BAAI/bge-base-en-v1.5)** (BGE bi-encoder, cosine similarity)  
Mean Recall@20: **1.000** | MRR: **0.897** | Precision@20: **0.568** | Hit Rate: **1.000**

| Query ID | Question | Recall@20 | Precision@20 | RR | 1st Rank | Hit |
|----------|----------|-----------|--------------|-----|----------|-----|
| q001 | What revenue and earnings fluctuation risks does Apple  | 1.000 | 0.400 | 1.000 | 1 | ✓ |
| q002 | What supply chain and component sourcing risks does App | 1.000 | 0.850 | 1.000 | 1 | ✓ |
| q003 | What macroeconomic conditions does Apple identify as bu | 1.000 | 0.850 | 1.000 | 1 | ✓ |
| q004 | What cybersecurity and data privacy risks are disclosed | 1.000 | 0.400 | 1.000 | 1 | ✓ |
| q005 | What risks does Apple identify related to its internati | 1.000 | 0.850 | 1.000 | 1 | ✓ |
| q006 | What legal and regulatory compliance risks does Apple i | 1.000 | 0.500 | 0.500 | 2 | ✓ |
| q007 | What technology platform and ecosystem competition risk | 1.000 | 1.000 | 1.000 | 1 | ✓ |
| q008 | What risks does Apple identify related to changes in co | 1.000 | 0.900 | 1.000 | 1 | ✓ |
| q009 | How does Apple describe competition in its product and  | 1.000 | 0.950 | 1.000 | 1 | ✓ |
| q010 | What are Apple's primary hardware product categories an | 1.000 | 0.500 | 1.000 | 1 | ✓ |
| q011 | How does Apple describe its research and development ac | 1.000 | 0.250 | 0.333 | 3 | ✓ |
| q012 | How does Apple recognize revenue from product sales and | 1.000 | 0.400 | 1.000 | 1 | ✓ |
| q013 | What were Apple's net income and earnings per share in  | 1.000 | 0.500 | 1.000 | 1 | ✓ |
| q014 | How does Apple account for income taxes and what is its | 1.000 | 0.750 | 1.000 | 1 | ✓ |
| q015 | What commercial paper and term debt obligations does Ap | 1.000 | 0.500 | 1.000 | 1 | ✓ |
| q016 | What does Apple disclose about its share repurchase and | 1.000 | 0.450 | 1.000 | 1 | ✓ |
| q017 | What revenue trends does management discuss for the Pro | 1.000 | 0.400 | 1.000 | 1 | ✓ |
| q018 | How does Apple discuss its operating expenses and cost  | 1.000 | 0.300 | 1.000 | 1 | ✓ |
| q019 | What foreign exchange rate exposures and hedging strate | 1.000 | 0.550 | 1.000 | 1 | ✓ |
| q020 | What interest rate risk and sensitivity does Apple disc | 1.000 | 0.050 | 0.100 | 10 | ✓ |

---

## Retrieval + Reranking Metrics (K=5)

Reranker: **cross-encoder/ms-marco-MiniLM-L-6-v2** (cross-encoder, logit scores)  
Mean Recall@5: **0.950** | MRR: **0.817** | Precision@5: **0.700** | Hit Rate: **0.950**

| Query ID | Question | Recall@5 | Precision@5 | RR | 1st Rank | Hit |
|----------|----------|----------|-------------|-----|----------|-----|
| q001 | What revenue and earnings fluctuation risks does Apple  | 1.000 | 0.800 | 1.000 | 1 | ✓ |
| q002 | What supply chain and component sourcing risks does App | 1.000 | 1.000 | 1.000 | 1 | ✓ |
| q003 | What macroeconomic conditions does Apple identify as bu | 1.000 | 0.800 | 1.000 | 1 | ✓ |
| q004 | What cybersecurity and data privacy risks are disclosed | 1.000 | 0.800 | 1.000 | 1 | ✓ |
| q005 | What risks does Apple identify related to its internati | 1.000 | 1.000 | 1.000 | 1 | ✓ |
| q006 | What legal and regulatory compliance risks does Apple i | 1.000 | 1.000 | 1.000 | 1 | ✓ |
| q007 | What technology platform and ecosystem competition risk | 1.000 | 1.000 | 1.000 | 1 | ✓ |
| q008 | What risks does Apple identify related to changes in co | 1.000 | 1.000 | 1.000 | 1 | ✓ |
| q009 | How does Apple describe competition in its product and  | 1.000 | 1.000 | 1.000 | 1 | ✓ |
| q010 | What are Apple's primary hardware product categories an | 1.000 | 0.400 | 1.000 | 1 | ✓ |
| q011 | How does Apple describe its research and development ac | 1.000 | 0.400 | 0.500 | 2 | ✓ |
| q012 | How does Apple recognize revenue from product sales and | 1.000 | 1.000 | 1.000 | 1 | ✓ |
| q013 | What were Apple's net income and earnings per share in  | 1.000 | 0.600 | 0.333 | 3 | ✓ |
| q014 | How does Apple account for income taxes and what is its | 1.000 | 0.600 | 1.000 | 1 | ✓ |
| q015 | What commercial paper and term debt obligations does Ap | 1.000 | 0.400 | 0.500 | 2 | ✓ |
| q016 | What does Apple disclose about its share repurchase and | 1.000 | 0.600 | 1.000 | 1 | ✓ |
| q017 | What revenue trends does management discuss for the Pro | 1.000 | 0.600 | 0.500 | 2 | ✓ |
| q018 | How does Apple discuss its operating expenses and cost  | 1.000 | 0.400 | 0.500 | 2 | ✓ |
| q019 | What foreign exchange rate exposures and hedging strate | 1.000 | 0.600 | 1.000 | 1 | ✓ |
| q020 | What interest rate risk and sensitivity does Apple disc | 0.000 | 0.000 | 0.000 | — | ✗ |

---

## Before vs After Reranking

| Metric | Retrieval | Reranking | Delta | Interpretation |
|--------|-----------|-----------|-------|----------------|
| MRR | 0.897 | 0.817 | -0.080 | No improvement |
| Precision@K | 0.568 | 0.700 | +0.132 | Higher = less noise in context |
| Coverage Recall | 1.000 | 0.950 | *(K differs)* | Expected decrease: K shrinks 20→5 |
| Hit Rate | 1.000 | 0.950 | -0.050 | Fraction of queries with ≥1 relevant chunk |

---

## Per-Question Breakdown

Showing both retrieval and reranking results per query with relevant items (ground truth).

| Query ID | Relevant Items | Ret RR | Ret Prec | Rnk RR | Rnk Prec | MRR Δ |
|----------|---------------|--------|----------|--------|----------|-------|
| q001 | 1A | 1.000 | 0.400 | 1.000 | 0.800 | +0.000 |
| q002 | 1A | 1.000 | 0.850 | 1.000 | 1.000 | +0.000 |
| q003 | 1A | 1.000 | 0.850 | 1.000 | 0.800 | +0.000 |
| q004 | 1A | 1.000 | 0.400 | 1.000 | 0.800 | +0.000 |
| q005 | 1A | 1.000 | 0.850 | 1.000 | 1.000 | +0.000 |
| q006 | 1A | 0.500 | 0.500 | 1.000 | 1.000 | +0.500 |
| q007 | 1A, 1 | 1.000 | 1.000 | 1.000 | 1.000 | +0.000 |
| q008 | 1A | 1.000 | 0.900 | 1.000 | 1.000 | +0.000 |
| q009 | 1, 1A | 1.000 | 0.950 | 1.000 | 1.000 | +0.000 |
| q010 | 1 | 1.000 | 0.500 | 1.000 | 0.400 | +0.000 |
| q011 | 1 | 0.333 | 0.250 | 0.500 | 0.400 | +0.167 |
| q012 | 8 | 1.000 | 0.400 | 1.000 | 1.000 | +0.000 |
| q013 | 8 | 1.000 | 0.500 | 0.333 | 0.600 | -0.667 |
| q014 | 8 | 1.000 | 0.750 | 1.000 | 0.600 | +0.000 |
| q015 | 8 | 1.000 | 0.500 | 0.500 | 0.400 | -0.500 |
| q016 | 8, 7 | 1.000 | 0.450 | 1.000 | 0.600 | +0.000 |
| q017 | 7 | 1.000 | 0.400 | 0.500 | 0.600 | -0.500 |
| q018 | 7 | 1.000 | 0.300 | 0.500 | 0.400 | -0.500 |
| q019 | 7A, 1A | 1.000 | 0.550 | 1.000 | 0.600 | +0.000 |
| q020 | 7A | 0.100 | 0.050 | 0.000 | 0.000 | -0.100 |

---

## Grounded Abstention Statistics

Grounded abstention quality is measured separately by `run_end_to_end.py`.
The evaluation framework (this report) measures retrieval quality only.

**Last verified result (Session 019 — 2026-06-01):**

| Category | Result | Interpretation |
|----------|--------|----------------|
| Positive questions (in-scope) | 5/5 CITED_ANSWER | Pipeline correctly generated cited answers |
| Negative questions (out-of-scope) | 3/3 GROUNDED_ABSTENTION | No hallucination — correct refusal |
| Validation failures | 0/8 | Zero citation or grounding failures |
| Grounded abstention rate | 100% (3/3) | All out-of-scope questions correctly refused |

> Re-run `python run_end_to_end.py` to refresh generation quality statistics.

---

## Conclusions

### Target Achievement

| Target | Value | Status |
|--------|-------|--------|
| MRR ≥ 0.70 (post-rerank) | 0.817 | MET |
| Recall@20 ≥ 0.80 (retrieval) | 1.000 | MET |

### Strengths

- **Reranking improves Precision@5 by +0.132:** Fewer noise chunks in the final generation context.
- **100% Hit Rate@20 (retrieval):** The bi-encoder always retrieves at least one relevant candidate — no total failures.

### Weaknesses and Risks

- **Single filing evaluated:** Results cover AAPL FY2023 10-K only. Multi-filing robustness untested.
- **Item-level ground truth:** Section-level relevance is a proxy for chunk-level relevance. Precise chunk annotations would give more discriminating metrics.

### Recommendations for Future Improvement

1. **Chunk-level annotation:** Add `relevant_chunk_ids` to queries.json for precise Recall@K measurement.
2. **Multi-filing evaluation:** Add MSFT, GOOGL, or multi-year filings to test cross-filing generalization.
3. **Chunk size comparison:** Re-index at cs512_co64 and cs1024_co128 and compare MRR across configs.
4. **RAGAS evaluation:** Run RAGAS milestone evaluation to score answer faithfulness and relevancy.

---

*Generated by `run_evaluation.py` — EarningsIQ Phase 1*