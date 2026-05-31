"""Central configuration loader for the EarningsIQ pipeline.

Loads companies.yaml, chunking.yaml, and embeddings.yaml.
Provides typed config objects and path-resolution helpers to all pipeline modules.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Load project-root .env on first import. Does not override vars already set in the shell,
# so pytest monkeypatch.setenv() and explicit shell exports always win.
load_dotenv(Path(__file__).parent.parent / ".env")


@dataclass
class FilingTarget:
    fiscal_year: str
    date_start: str
    date_end: str
    enabled: bool


@dataclass
class FilingConfig:
    form_type: str
    targets: list[FilingTarget]


@dataclass
class CompanyConfig:
    ticker: str
    cik: str
    name: str
    enabled: bool
    filings: list[FilingConfig]


@dataclass
class ChunkConfig:
    name: str
    chunk_size: int
    chunk_overlap: int
    separators: list[str]


@dataclass
class EmbeddingConfig:
    name: str
    model_id: str
    dimensions: int
    query_instruction: str
    passage_instruction: str
    normalize: bool
    batch_size: int


class Config:
    """Loads and exposes all YAML configuration for the EarningsIQ pipeline."""

    ROOT: Path = Path(__file__).parent.parent
    CONFIGS_DIR: Path = ROOT / "configs"
    DATA_DIR: Path = ROOT / "data"

    def get_enabled_companies(self) -> list[CompanyConfig]:
        """Return all companies with enabled: true from companies.yaml."""
        raw = yaml.safe_load((self.CONFIGS_DIR / "companies.yaml").read_text())
        result: list[CompanyConfig] = []
        for c in raw["companies"]:
            if not c.get("enabled", False):
                continue
            filings = [
                FilingConfig(
                    form_type=f["form_type"],
                    targets=[
                        FilingTarget(
                            fiscal_year=t["fiscal_year"],
                            date_start=t["date_start"],
                            date_end=t["date_end"],
                            enabled=t.get("enabled", True),
                        )
                        for t in f.get("targets", [])
                    ],
                )
                for f in c.get("filings", [])
            ]
            result.append(
                CompanyConfig(
                    ticker=c["ticker"],
                    cik=c["cik"],
                    name=c["name"],
                    enabled=c["enabled"],
                    filings=filings,
                )
            )
        return result

    def get_active_chunk_config(self) -> ChunkConfig:
        """Return the active chunk config, respecting CHUNK_CONFIG env var override."""
        raw = yaml.safe_load((self.CONFIGS_DIR / "chunking.yaml").read_text())
        name = os.environ.get("CHUNK_CONFIG", raw["active_config"])
        cfg = raw["configs"][name]
        return ChunkConfig(
            name=name,
            chunk_size=cfg["chunk_size"],
            chunk_overlap=cfg["chunk_overlap"],
            separators=cfg["separators"],
        )

    def get_active_embedding_config(self) -> EmbeddingConfig:
        """Return the active embedding config, respecting EMBEDDING_MODEL env var override."""
        raw = yaml.safe_load((self.CONFIGS_DIR / "embeddings.yaml").read_text())
        name = os.environ.get("EMBEDDING_MODEL", raw["active_model"])
        cfg = raw["models"][name]
        return EmbeddingConfig(
            name=name,
            model_id=cfg["model_id"],
            dimensions=cfg["dimensions"],
            query_instruction=cfg.get("query_instruction", ""),
            passage_instruction=cfg.get("passage_instruction", ""),
            normalize=cfg.get("normalize", True),
            batch_size=cfg.get("batch_size", 32),
        )

    def get_raw_path(self, ticker: str, form_type: str, fiscal_year: str) -> Path:
        """Return canonical path: data/raw/{ticker}/{form_type}/{fiscal_year}/"""
        return self.DATA_DIR / "raw" / ticker / form_type / fiscal_year

    def get_processed_path(self, ticker: str, form_type: str, fiscal_year: str) -> Path:
        """Return canonical path: data/processed/{ticker}/{form_type}/{fiscal_year}/"""
        return self.DATA_DIR / "processed" / ticker / form_type / fiscal_year

    def get_chunks_path(
        self, ticker: str, form_type: str, fiscal_year: str, chunk_config: ChunkConfig
    ) -> Path:
        """Return path: data/chunks/{ticker}/{form_type}/{fiscal_year}/chunks_cs{size}_co{overlap}.jsonl"""
        filename = (
            f"chunks_cs{chunk_config.chunk_size}_co{chunk_config.chunk_overlap}.jsonl"
        )
        return self.DATA_DIR / "chunks" / ticker / form_type / fiscal_year / filename
