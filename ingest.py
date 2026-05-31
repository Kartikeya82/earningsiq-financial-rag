"""EarningsIQ ingestion pipeline entry point.

Runs the full download -> extract -> chunk pipeline for all enabled
companies defined in configs/companies.yaml.

Usage:
    python ingest.py
    python ingest.py --ticker AAPL
    python ingest.py --ticker AAPL --fiscal-year FY2023
"""

from __future__ import annotations

import argparse
import sys


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    raise NotImplementedError


def run_pipeline(ticker: str | None = None, fiscal_year: str | None = None) -> int:
    """Run ingestion for all enabled companies, or a specific company.

    For each enabled company and filing target in companies.yaml:
        1. Download filing from SEC EDGAR
        2. Validate download
        3. Extract text from PDF
        4. Validate extraction
        5. Chunk extracted text
        6. Validate chunks

    Args:
        ticker: Process only this ticker symbol. None means all enabled.
        fiscal_year: Process only this fiscal year label. None means all enabled.

    Returns:
        Exit code -- 0 on success, 1 on any stage failure.
    """
    raise NotImplementedError


if __name__ == "__main__":
    sys.exit(run_pipeline())
