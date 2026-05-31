"""Semantic retrieval over ChromaDB for EarningsIQ.

## Learning: Key Retrieval Concepts

### Semantic Search
Unlike keyword search (exact term matching), semantic search embeds the query
into the same vector space as the indexed documents. Similarity is measured
geometrically: chunks whose meaning is close to the query end up with nearby
vectors and therefore receive high scores, even when they share no exact words
with the query. This enables "Apple financial risk" to match "The Company may
experience revenue shortfalls" without any overlapping tokens.

### Query Embeddings
BGE uses *asymmetric* retrieval: passages and queries get different prefixes
before encoding. Passages are prefixed with ``passage_instruction`` at index
time (handled by embedder.py). Queries are prefixed with ``query_instruction``
at retrieval time (handled here). This asymmetry improves relevance because the
model learns that a short question and a long informational passage should have
high cosine similarity even though their structures differ.

### Metadata Filtering
All companies share one ChromaDB collection; the ticker stored in each chunk's
metadata acts as a partition key. A ``where`` filter is applied at query time so
that similarity search only considers chunks belonging to the requested company
(and optionally a specific form_type or fiscal_year). This avoids confusing
Apple risk factors with Microsoft risk factors even when their language is
similar. ChromaDB requires the ``$and`` operator for two or more filter
conditions; a single condition uses the direct key syntax.

### Top-K Retrieval
Retrieval returns the top-K most similar chunks (default K=20) as candidates
for the reranker. A large K at this stage preserves recall: some semantically
relevant chunks may not rank first (embedding similarity is coarse-grained
compared with a cross-encoder). The reranker in Phase 6 will reduce the
candidate list to a smaller set (typically top-5) before context assembly.
ChromaDB raises if ``n_results`` exceeds collection size, so this module clamps
``n_results = min(top_k, collection.count())`` before every query.

---

## Why ``score = 1.0 - distance`` is valid for cosine distance

ChromaDB's cosine distance metric is configured via ``hnsw:space = "cosine"``
in ``get_or_create_collection`` (see indexer.py). ChromaDB defines cosine
distance as::

    distance = 1 - cosine_similarity

Embeddings are L2-normalised before indexing (``normalize_embeddings=True`` in
embedder.py). For L2-normalised vectors, cosine similarity equals the dot
product and lies in [-1, 1], so distance lies in [0, 2]. Inverting this
relationship gives::

    score = 1.0 - distance  ∈ [-1, 1]

A score of 1.0 means the query vector is identical to the chunk vector; 0.0
means orthogonal (unrelated); negative values mean opposite. ChromaDB returns
results sorted ascending by distance, which is equivalent to descending by
score, so the output list is already relevance-ranked with the best match first.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, TypedDict

import chromadb

from src.config import ChunkConfig, CompanyConfig, EmbeddingConfig
from src.indexing.indexer import collection_name

logger = logging.getLogger(__name__)


class RetrievalResult(TypedDict):
    chunk_id: str
    text: str
    score: float
    rank: int
    ticker: str
    company_name: str
    form_type: str
    fiscal_year: str
    section_label: str
    item_number: str
    block_index: int
    chunk_index: int


def _build_where(
    ticker: str,
    form_type: str | None,
    fiscal_year: str | None,
) -> dict[str, Any]:
    """Build a ChromaDB where-clause dict.

    Single condition uses direct key syntax; two or more require ``$and``.
    ChromaDB raises on ``$and`` with fewer than two elements, so single
    conditions must never be wrapped.
    """
    conditions: list[dict[str, str]] = [{"ticker": ticker}]
    if form_type is not None:
        conditions.append({"form_type": form_type})
    if fiscal_year is not None:
        conditions.append({"fiscal_year": fiscal_year})
    if len(conditions) == 1:
        return dict(conditions[0])
    return {"$and": conditions}


def retrieve_chunks(
    query: str,
    company: CompanyConfig,
    embedding_config: EmbeddingConfig,
    chunk_config: ChunkConfig,
    chroma_root: Path,
    top_k: int = 20,
    form_type: str | None = None,
    fiscal_year: str | None = None,
) -> list[RetrievalResult]:
    """Retrieve the top-K most relevant chunks for a natural language query.

    Embeds the query using the BGE query_instruction prefix, queries ChromaDB
    with a metadata filter on ticker (and optionally form_type, fiscal_year),
    and returns results ranked descending by cosine similarity score.

    Args:
        query: Natural language question or search string.
        company: Company to filter results to (uses ticker as metadata key).
        embedding_config: Embedding model config — provides model_id,
            query_instruction, normalize, and dimensions.
        chunk_config: Chunk configuration — used to derive the collection name.
        chroma_root: Root directory of the persistent ChromaDB database.
        top_k: Maximum number of results to return. Default 20 (pre-reranking).
            Clamped to collection.count() to avoid ChromaDB errors.
        form_type: Optional filing type filter (e.g. "10-K"). When None, all
            form types in the collection are searched.
        fiscal_year: Optional fiscal year filter (e.g. "FY2023"). When None,
            all years in the collection are searched.

    Returns:
        List of RetrievalResult dicts sorted descending by score, ranked 1…N.
        Returns an empty list if the collection is missing or empty.
    """
    col_name = collection_name(embedding_config, chunk_config)
    client = chromadb.PersistentClient(path=str(chroma_root))

    try:
        collection = client.get_collection(col_name)
    except Exception:
        logger.warning("Collection %r not found at %s", col_name, chroma_root)
        return []

    count = collection.count()
    if count == 0:
        logger.warning("Collection %s is empty — returning no results", col_name)
        return []

    n_results = min(top_k, count)

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(embedding_config.model_id)
    query_text = embedding_config.query_instruction + query
    vector = model.encode(
        [query_text],
        normalize_embeddings=embedding_config.normalize,
        convert_to_numpy=True,
    )

    where = _build_where(company.ticker, form_type, fiscal_year)

    raw: Any = collection.query(
        query_embeddings=[vector[0].tolist()],
        n_results=n_results,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    ids: list[str] = raw["ids"][0]
    documents: list[str] = raw["documents"][0]
    metadatas: list[dict[str, Any]] = raw["metadatas"][0]
    distances: list[float] = raw["distances"][0]

    results: list[RetrievalResult] = []
    for rank, (cid, text, meta, dist) in enumerate(
        zip(ids, documents, metadatas, distances, strict=True), start=1
    ):
        results.append(
            RetrievalResult(
                chunk_id=cid,
                text=text,
                score=1.0 - dist,
                rank=rank,
                ticker=str(meta.get("ticker", "")),
                company_name=str(meta.get("company_name", "")),
                form_type=str(meta.get("form_type", "")),
                fiscal_year=str(meta.get("fiscal_year", "")),
                section_label=str(meta.get("section_label", "")),
                item_number=str(meta.get("item_number", "")),
                block_index=int(meta.get("block_index", 0)),
                chunk_index=int(meta.get("chunk_index", 0)),
            )
        )

    logger.info(
        "Retrieved %d results for query %r (collection=%s, top_k=%d)",
        len(results),
        query[:60],
        col_name,
        top_k,
    )
    return results


def validate_retriever(
    embedding_config: EmbeddingConfig,
    chunk_config: ChunkConfig,
    chroma_root: Path,
) -> bool:
    """Verify the retrieval pipeline is functional against an indexed collection.

    Checks (in order):
    1. Collection exists in the ChromaDB instance
    2. Collection count > 0
    3. Smoke query returns at least one result
    4. First result contains all required metadata fields
    5. Score (1.0 - distance) lies in [-1, 1]

    Args:
        embedding_config: Embedding model configuration.
        chunk_config: Chunk configuration (used to derive collection name).
        chroma_root: Root directory of the persistent ChromaDB database.

    Returns:
        True if all checks pass.
    """
    col_name = collection_name(embedding_config, chunk_config)

    try:
        client = chromadb.PersistentClient(path=str(chroma_root))
        existing = [c.name for c in client.list_collections()]
        if col_name not in existing:
            logger.warning("Collection %r not found at %s", col_name, chroma_root)
            return False
        collection = client.get_collection(col_name)
    except Exception as exc:
        logger.warning("Cannot open ChromaDB at %s: %s", chroma_root, exc)
        return False

    count = collection.count()
    if count == 0:
        logger.warning("Collection %s is empty — nothing to retrieve", col_name)
        return False

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(embedding_config.model_id)
    smoke_query = "What are the company's primary risk factors?"
    query_text = embedding_config.query_instruction + smoke_query
    vector = model.encode(
        [query_text],
        normalize_embeddings=embedding_config.normalize,
        convert_to_numpy=True,
    )

    try:
        raw: Any = collection.query(
            query_embeddings=[vector[0].tolist()],
            n_results=min(5, count),
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        logger.warning("Smoke query failed: %s", exc)
        return False

    ids: list[str] = raw.get("ids", [[]])[0]
    metadatas: list[dict[str, Any]] = raw.get("metadatas", [[]])[0]
    distances: list[float] = raw.get("distances", [[]])[0]

    if not ids:
        logger.warning("Smoke query returned no results from collection %s", col_name)
        return False

    required_meta = {
        "ticker",
        "company_name",
        "form_type",
        "fiscal_year",
        "section_label",
    }
    first_meta = metadatas[0] if metadatas else {}
    missing = required_meta - set(first_meta.keys())
    if missing:
        logger.warning("Smoke result missing metadata fields: %s", missing)
        return False

    if distances:
        score = 1.0 - distances[0]
        if not (-1.0 <= score <= 1.0):
            logger.warning(
                "Score %.4f out of expected range [-1, 1] (distance=%.4f)",
                score,
                distances[0],
            )
            return False

    logger.info(
        "validate_retriever passed: collection=%s, count=%d, smoke_results=%d",
        col_name,
        count,
        len(ids),
    )
    return True
