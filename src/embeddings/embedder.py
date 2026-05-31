"""SEC filing chunk embedder.

How embeddings are generated
-----------------------------
Each chunk's ``text`` field is prefixed with the configured ``passage_instruction``
(e.g. "Represent this passage for retrieval: ") before being passed to
SentenceTransformer.encode(). The model processes texts in batches of
``batch_size`` (32 for BGE Base) and returns a 2-D float32 array of shape
(n_chunks, dimensions). Embeddings are L2-normalised so cosine similarity
equals the dot product — required by ChromaDB's cosine distance metric.

Where embeddings are stored
----------------------------
Output is written to:
  data/embeddings/{ticker}/{form_type}/{fiscal_year}/
    embeddings_{model_name}_cs{chunk_size}_co{chunk_overlap}.jsonl

Each line is a JSON object containing all 15 original chunk fields plus two
new fields: ``embedding`` (list[float]) and ``embedded_at`` (ISO timestamp).

How ChromaDB collections are organised
----------------------------------------
Collections are named  earningsiq_{model_name}_cs{chunk_size}_co{chunk_overlap}
so that embedding-model and chunk-config combinations never share a collection
(dimension mismatch would corrupt retrieval). All companies share one collection;
company identity is a metadata filter at query time.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config import ChunkConfig, CompanyConfig, EmbeddingConfig

logger = logging.getLogger(__name__)


def embed_chunks(
    chunks_path: Path,
    company: CompanyConfig,
    chunk_config: ChunkConfig,
    embedding_config: EmbeddingConfig,
    embeddings_root: Path,
) -> Path:
    """Generate embeddings for every chunk in a JSONL file.

    Reads chunks_path, encodes each chunk's text using the configured
    SentenceTransformer model, and writes one record per chunk to an output
    JSONL file. All 15 original metadata fields are preserved; two fields are
    added: ``embedding`` and ``embedded_at``.

    Idempotent: returns the existing output path without re-embedding if the
    output file already exists.

    Args:
        chunks_path: Path to the input chunks JSONL file.
        company: Company configuration (for output path construction).
        chunk_config: Chunk configuration (for output path construction).
        embedding_config: Embedding model configuration.
        embeddings_root: Root directory for embedding JSONL storage.

    Returns:
        Path to the written embeddings JSONL file.

    Raises:
        RuntimeError: If the chunks file is missing or unreadable.
    """
    if not chunks_path.exists():
        raise RuntimeError(f"Chunks file not found: {chunks_path}")

    try:
        chunks: list[dict[str, Any]] = [
            json.loads(line)
            for line in chunks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(f"Cannot read chunks file {chunks_path}: {exc}") from exc

    form_type: str = chunks[0]["form_type"]
    fiscal_year: str = chunks[0]["fiscal_year"]
    output_dir = embeddings_root / company.ticker / form_type / fiscal_year
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = (
        f"embeddings_{embedding_config.name}"
        f"_cs{chunk_config.chunk_size}_co{chunk_config.chunk_overlap}.jsonl"
    )
    output_path = output_dir / filename

    if output_path.exists():
        logger.info(
            "Already embedded: %s %s — skipping",
            company.ticker,
            filename,
        )
        return output_path

    from sentence_transformers import SentenceTransformer

    logger.info(
        "Loading model %s for %s (%d chunks)",
        embedding_config.model_id,
        company.ticker,
        len(chunks),
    )
    model = SentenceTransformer(embedding_config.model_id)

    texts = [embedding_config.passage_instruction + chunk["text"] for chunk in chunks]

    logger.info(
        "Encoding %d chunks in batches of %d", len(texts), embedding_config.batch_size
    )
    vectors = model.encode(
        texts,
        batch_size=embedding_config.batch_size,
        show_progress_bar=True,
        normalize_embeddings=embedding_config.normalize,
        convert_to_numpy=True,
    )

    embedded_at = datetime.now(UTC).isoformat()

    with output_path.open("w", encoding="utf-8") as f:
        for chunk, vector in zip(chunks, vectors, strict=True):
            record: dict[str, Any] = {
                **chunk,
                "embedding": vector.tolist(),
                "embedded_at": embedded_at,
            }
            f.write(json.dumps(record) + "\n")

    logger.info(
        "Embedded %d chunks → %s",
        len(chunks),
        output_path,
    )
    return output_path


def validate_embeddings(
    embeddings_path: Path,
    expected_dim: int,
    expected_count: int | None = None,
) -> bool:
    """Validate embedding JSONL output quality.

    Checks (in order):
    1. File exists
    2. All lines are valid JSON
    3. Total records > 0
    4. Every record has a non-empty ``embedding`` field
    5. All embedding vectors have the expected dimension
    6. No embedding is all-zeros (indicates a failed encoding)
    7. All ``chunk_id`` values are unique
    8. Count matches ``expected_count`` when provided

    Args:
        embeddings_path: Path to the embeddings JSONL file.
        expected_dim: Expected embedding vector length (e.g. 768 for BGE Base).
        expected_count: If provided, the record count must equal this value.

    Returns:
        True if all checks pass.
    """
    if not embeddings_path.exists():
        logger.warning("Embeddings file not found: %s", embeddings_path)
        return False

    records: list[dict[str, Any]] = []
    try:
        for line_num, line in enumerate(
            embeddings_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                logger.warning(
                    "Invalid JSON on line %d of %s: %s", line_num, embeddings_path, exc
                )
                return False
    except OSError as exc:
        logger.warning("Cannot read embeddings file %s: %s", embeddings_path, exc)
        return False

    if not records:
        logger.warning("No records found in %s", embeddings_path)
        return False

    chunk_ids: list[str] = []
    for i, record in enumerate(records):
        emb = record.get("embedding")
        if not emb:
            logger.warning(
                "Record %d has missing or empty embedding in %s", i, embeddings_path
            )
            return False
        if len(emb) != expected_dim:
            logger.warning(
                "Record %d has dimension %d, expected %d in %s",
                i,
                len(emb),
                expected_dim,
                embeddings_path,
            )
            return False
        if all(v == 0.0 for v in emb):
            logger.warning("Record %d has all-zero embedding in %s", i, embeddings_path)
            return False
        chunk_ids.append(record.get("chunk_id", ""))

    if len(set(chunk_ids)) != len(chunk_ids):
        logger.warning("Duplicate chunk_ids found in %s", embeddings_path)
        return False

    if expected_count is not None and len(records) != expected_count:
        logger.warning(
            "Expected %d records, found %d in %s",
            expected_count,
            len(records),
            embeddings_path,
        )
        return False

    logger.info(
        "Embeddings validation passed: %s (%d records, dim=%d)",
        embeddings_path,
        len(records),
        expected_dim,
    )
    return True
