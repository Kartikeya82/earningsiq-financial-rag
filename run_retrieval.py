"""Temporary validation script — real retrieval quality check against AAPL FY2023.

Run: python run_retrieval.py

Not part of the production pipeline. Delete after validation is complete.
"""

from __future__ import annotations

from pathlib import Path

from src.config import Config
from src.retrieval.retriever import retrieve_chunks, validate_retriever

QUERIES = [
    "What are Apple's major risk factors?",
    "How does Apple generate revenue?",
    "What does Apple say about competition?",
]

CHROMA_ROOT = Path("data/chroma")
PREVIEW_CHARS = 300
FORM_TYPE = "10-K"
FISCAL_YEAR = "FY2023"


def _divider(char: str = "-", width: int = 72) -> str:
    return char * width


def main() -> None:
    cfg = Config()
    embedding_config = cfg.get_active_embedding_config()
    chunk_config = cfg.get_active_chunk_config()
    companies = cfg.get_enabled_companies()

    aapl = next((c for c in companies if c.ticker == "AAPL"), None)
    if aapl is None:
        print(
            "ERROR: AAPL not found in enabled companies. Check configs/companies.yaml."
        )
        return

    print(_divider("="))
    print("EarningsIQ — Retrieval Validation")
    print(
        f"  Collection  : earningsiq_{embedding_config.name}_cs{chunk_config.chunk_size}_co{chunk_config.chunk_overlap}"
    )
    print(f"  Company     : {aapl.name} ({aapl.ticker})")
    print(f"  Form type   : {FORM_TYPE}")
    print(f"  Fiscal year : {FISCAL_YEAR}")
    print(f"  ChromaDB    : {CHROMA_ROOT.resolve()}")
    print(_divider("="))

    print("\n[1/2] Running validate_retriever() ...")
    valid = validate_retriever(embedding_config, chunk_config, CHROMA_ROOT)
    status = "PASS" if valid else "FAIL"
    print(f"  validate_retriever() -> {status}")

    if not valid:
        print("\nERROR: Retriever validation failed. Cannot run queries.")
        return

    print(f"\n[2/2] Running {len(QUERIES)} retrieval queries ...")

    for q_idx, query in enumerate(QUERIES, start=1):
        print()
        print(_divider("="))
        print(f"Query {q_idx}/{len(QUERIES)}: {query}")
        print(_divider("="))

        results = retrieve_chunks(
            query=query,
            company=aapl,
            embedding_config=embedding_config,
            chunk_config=chunk_config,
            chroma_root=CHROMA_ROOT,
            top_k=5,
            form_type=FORM_TYPE,
            fiscal_year=FISCAL_YEAR,
        )

        if not results:
            print("  No results returned.")
            continue

        print(f"  Returned {len(results)} result(s)\n")

        for r in results:
            print(_divider("-"))
            print(f"  Rank         : {r['rank']}")
            print(f"  Score        : {r['score']:.4f}")
            print(f"  Section      : {r['section_label']}")
            print(f"  Item Number  : {r['item_number']}")
            preview = r["text"][:PREVIEW_CHARS].replace("\n", " ")
            print(f"  Text preview : {preview}")

    print()
    print(_divider("="))
    print("Validation complete.")
    print(_divider("="))


if __name__ == "__main__":
    main()
