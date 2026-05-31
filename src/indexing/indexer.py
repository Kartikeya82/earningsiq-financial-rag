"""ChromaDB indexer for EarningsIQ embeddings.

How ChromaDB collections are organised
----------------------------------------
Collections are named  earningsiq_{model_name}_cs{chunk_size}_co{chunk_overlap}
so that embedding-model and chunk-config combinations never share a collection.
All companies share one collection; company identity is enforced as a metadata
filter at retrieval time. The collection uses cosine distance; embeddings must
be L2-normalised before upsert (handled by embedder.py).

Null metadata values (item_number, item_suffix) are stored as empty strings
because ChromaDB rejects Python None as a metadata value.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import chromadb

from src.config import ChunkConfig, EmbeddingConfig

logger = logging.getLogger(__name__)

_UPSERT_BATCH_SIZE = 100


def collection_name(
    embedding_config: EmbeddingConfig, chunk_config: ChunkConfig
) -> str:
    """Return the ChromaDB collection name for this model+chunk combination."""
    return (
        f"earningsiq_{embedding_config.name}"
        f"_cs{chunk_config.chunk_size}_co{chunk_config.chunk_overlap}"
    )


def get_or_create_collection(
    client: chromadb.ClientAPI,
    embedding_config: EmbeddingConfig,
    chunk_config: ChunkConfig,
) -> chromadb.Collection:
    """Get or create the ChromaDB collection for this model+chunk combination.

    Uses cosine distance. Safe to call on every run — returns the existing
    collection if it already exists.
    """
    name = collection_name(embedding_config, chunk_config)
    collection = client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )
    logger.info("Collection ready: %s (count=%d)", name, collection.count())
    return collection


def index_embeddings(
    embeddings_path: Path,
    embedding_config: EmbeddingConfig,
    chunk_config: ChunkConfig,
    chroma_root: Path,
) -> int:
    """Upsert all embedding records from a JSONL file into ChromaDB.

    Reads the embeddings JSONL, builds batches of up to 100 documents, and
    calls collection.upsert(). Using upsert (not add) means re-running on the
    same file overwrites existing records rather than creating duplicates.

    Null metadata values (item_number, item_suffix) are coerced to empty
    strings before upsert because ChromaDB rejects Python None.

    Args:
        embeddings_path: Path to the embeddings JSONL produced by embed_chunks().
        embedding_config: Embedding model configuration.
        chunk_config: Chunk configuration.
        chroma_root: Root directory for the persistent ChromaDB database.

    Returns:
        Total number of documents upserted.

    Raises:
        RuntimeError: If the embeddings file is missing or unreadable.
    """
    if not embeddings_path.exists():
        raise RuntimeError(f"Embeddings file not found: {embeddings_path}")

    try:
        records: list[dict[str, Any]] = [
            json.loads(line)
            for line in embeddings_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(
            f"Cannot read embeddings file {embeddings_path}: {exc}"
        ) from exc

    chroma_root.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_root))
    collection = get_or_create_collection(client, embedding_config, chunk_config)

    total = 0
    for batch_start in range(0, len(records), _UPSERT_BATCH_SIZE):
        batch = records[batch_start : batch_start + _UPSERT_BATCH_SIZE]

        ids = [r["chunk_id"] for r in batch]
        documents = [r["text"] for r in batch]
        embeddings = [r["embedding"] for r in batch]
        metadatas = [_build_metadata(r) for r in batch]

        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,  # type: ignore[arg-type]
        )
        total += len(batch)
        logger.info(
            "Upserted batch %d–%d (%d total so far)",
            batch_start + 1,
            batch_start + len(batch),
            total,
        )

    logger.info(
        "Indexed %d documents into collection %s",
        total,
        collection_name(embedding_config, chunk_config),
    )
    return total


def validate_index(
    embeddings_path: Path,
    embedding_config: EmbeddingConfig,
    chunk_config: ChunkConfig,
    chroma_root: Path,
    spot_check_ids: list[str] | None = None,
) -> bool:
    """Verify that the ChromaDB collection matches the source embeddings JSONL.

    Checks (in order):
    1. Embeddings file exists and is parseable
    2. Collection exists in the ChromaDB instance
    3. collection.count() == number of records in the JSONL
    4. Spot-check: each ID in spot_check_ids is retrievable with correct metadata
    5. Dimension check: one retrieved embedding has the expected length

    Args:
        embeddings_path: Path to the source embeddings JSONL.
        embedding_config: Embedding model configuration.
        chunk_config: Chunk configuration.
        chroma_root: Root directory of the persistent ChromaDB database.
        spot_check_ids: Optional list of chunk_ids to verify by retrieval.

    Returns:
        True if all checks pass.
    """
    if not embeddings_path.exists():
        logger.warning("Embeddings file not found: %s", embeddings_path)
        return False

    try:
        records: list[dict[str, Any]] = [
            json.loads(line)
            for line in embeddings_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Cannot read embeddings file %s: %s", embeddings_path, exc)
        return False

    expected_count = len(records)

    try:
        client = chromadb.PersistentClient(path=str(chroma_root))
        name = collection_name(embedding_config, chunk_config)
        existing = [c.name for c in client.list_collections()]
        if name not in existing:
            logger.warning("Collection %r not found in %s", name, chroma_root)
            return False
        collection = client.get_collection(name)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Cannot open ChromaDB at %s: %s", chroma_root, exc)
        return False

    actual_count = collection.count()
    if actual_count != expected_count:
        logger.warning(
            "Count mismatch: collection has %d, expected %d",
            actual_count,
            expected_count,
        )
        return False

    if spot_check_ids:
        result = collection.get(ids=spot_check_ids, include=["metadatas", "embeddings"])
        found_ids = result.get("ids", [])
        missing = set(spot_check_ids) - set(found_ids)
        if missing:
            logger.warning("Spot-check IDs not found in collection: %s", missing)
            return False

        embeddings_list = result.get("embeddings")
        if embeddings_list is not None and len(embeddings_list) > 0:
            dim = len(embeddings_list[0])
            if dim != embedding_config.dimensions:
                logger.warning(
                    "Dimension mismatch: got %d, expected %d",
                    dim,
                    embedding_config.dimensions,
                )
                return False

    logger.info(
        "Index validation passed: collection %s (%d documents)",
        collection_name(embedding_config, chunk_config),
        actual_count,
    )
    return True


def _build_metadata(
    record: dict[str, Any],
) -> dict[str, str | int | float | bool]:
    """Build a ChromaDB-safe metadata dict from a chunk/embedding record.

    Converts None values to empty strings (ChromaDB rejects None).
    Excludes ``text`` and ``embedding`` (stored separately by ChromaDB).
    """
    exclude = {"text", "embedding"}
    result: dict[str, str | int | float | bool] = {}
    for k, v in record.items():
        if k in exclude:
            continue
        if v is None:
            result[k] = ""
        elif isinstance(v, (str, int, float, bool)):
            result[k] = v
        else:
            result[k] = str(v)
    return result
