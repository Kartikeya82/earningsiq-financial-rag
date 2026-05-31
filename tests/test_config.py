"""Tests for src/config.py -- configuration loading and path resolution."""

from __future__ import annotations

import pytest

from src.config import ChunkConfig, Config, EmbeddingConfig


class TestConfig:
    def test_companies_yaml_loads(self) -> None:
        config = Config()
        companies = config.get_enabled_companies()
        assert isinstance(companies, list)
        assert len(companies) >= 1

    def test_enabled_companies_only(self) -> None:
        config = Config()
        companies = config.get_enabled_companies()
        assert all(c.enabled for c in companies)

    def test_disabled_companies_excluded(self) -> None:
        config = Config()
        companies = config.get_enabled_companies()
        tickers = {c.ticker for c in companies}
        assert "MSFT" not in tickers
        assert "GOOGL" not in tickers
        assert "AMZN" not in tickers

    def test_active_chunk_config_resolves(self) -> None:
        config = Config()
        chunk = config.get_active_chunk_config()
        assert isinstance(chunk, ChunkConfig)
        assert chunk.chunk_size > 0
        assert chunk.chunk_overlap >= 0
        assert isinstance(chunk.separators, list)

    def test_chunk_config_env_var_override(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CHUNK_CONFIG", "cs256_co32")
        config = Config()
        chunk = config.get_active_chunk_config()
        assert chunk.name == "cs256_co32"
        assert chunk.chunk_size == 256
        assert chunk.chunk_overlap == 32

    def test_active_embedding_config_resolves(self) -> None:
        config = Config()
        emb = config.get_active_embedding_config()
        assert isinstance(emb, EmbeddingConfig)
        assert emb.dimensions > 0
        assert emb.model_id != ""

    def test_embedding_model_env_var_override(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EMBEDDING_MODEL", "bge-small")
        config = Config()
        emb = config.get_active_embedding_config()
        assert emb.name == "bge-small"
        assert emb.dimensions == 384

    def test_raw_path_structure(self) -> None:
        config = Config()
        path = config.get_raw_path("AAPL", "10-K", "FY2023")
        assert path.parts[-3:] == ("AAPL", "10-K", "FY2023")
        assert "raw" in path.parts

    def test_processed_path_structure(self) -> None:
        config = Config()
        path = config.get_processed_path("AAPL", "10-K", "FY2023")
        assert path.parts[-3:] == ("AAPL", "10-K", "FY2023")
        assert "processed" in path.parts

    def test_chunks_path_includes_config_params(self) -> None:
        config = Config()
        chunk = config.get_active_chunk_config()
        path = config.get_chunks_path("AAPL", "10-K", "FY2023", chunk)
        assert f"cs{chunk.chunk_size}" in path.name
        assert f"co{chunk.chunk_overlap}" in path.name
        assert path.suffix == ".jsonl"
        assert "chunks" in path.parts
