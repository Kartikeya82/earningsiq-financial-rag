"""Temporary operational validation script — download AAPL FY2023 10-K.

Uses the existing Config, download_filing, and validate_download implementations.
Contains no new business logic.

Run from the project root:
    python run_download.py

Remove this file once ingest.py is fully wired and extractor.py is implemented.
"""

from __future__ import annotations

import logging
import sys

from src.config import Config
from src.ingestion.downloader import download_filing, validate_download


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stdout,
        format="%(levelname)s  %(message)s",
    )

    config = Config()

    companies = {c.ticker: c for c in config.get_enabled_companies()}
    if "AAPL" not in companies:
        print(
            "ERROR: AAPL not found in enabled companies (check configs/companies.yaml)"
        )
        return 1

    aapl = companies["AAPL"]

    filing = next((f for f in aapl.filings if f.form_type == "10-K"), None)
    if filing is None:
        print("ERROR: No 10-K filing configured for AAPL")
        return 1

    target = next(
        (t for t in filing.targets if t.fiscal_year == "FY2023" and t.enabled),
        None,
    )
    if target is None:
        print("ERROR: FY2023 10-K target not found or not enabled for AAPL")
        return 1

    raw_root = config.DATA_DIR / "raw"
    output_dir = raw_root / aapl.ticker / filing.form_type / target.fiscal_year

    print(f"Ticker:      {aapl.ticker}  ({aapl.name})")
    print(f"Form:        {filing.form_type}  {target.fiscal_year}")
    print(f"Date range:  {target.date_start} to {target.date_end}")
    print(f"Output:      {output_dir}")
    print()

    try:
        manifest_path = download_filing(aapl, target, raw_root, filing.form_type)
    except RuntimeError as exc:
        print(f"DOWNLOAD FAILED: {exc}")
        return 1

    valid = validate_download(manifest_path)

    print()
    print(f"Status:    {'OK' if valid else 'INVALID'}")
    print(f"Manifest:  {manifest_path}")
    print(f"Valid:     {valid}")

    return 0 if valid else 1


if __name__ == "__main__":
    sys.exit(main())
