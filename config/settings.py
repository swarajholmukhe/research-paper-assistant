"""
Loads config/config.yaml + environment variables (.env) into a single
Settings object used throughout the app.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config" / "config.yaml"


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class Settings:
    raw: dict[str, Any] = field(default_factory=dict)

    # convenience accessors -------------------------------------------------
    @property
    def llm_provider(self) -> str:
        return self.raw["llm"]["provider"]

    @property
    def llm_model(self) -> str:
        return self.raw["llm"]["model"]

    @property
    def ollama_model(self) -> str:
        return self.raw["llm"]["ollama_model"]

    @property
    def llm_temperature(self) -> float:
        return self.raw["llm"]["temperature"]

    @property
    def embedding_provider(self) -> str:
        return self.raw["embeddings"]["provider"]

    @property
    def embedding_model(self) -> str:
        return self.raw["embeddings"]["model"]

    @property
    def reranker_enabled(self) -> bool:
        return self.raw["reranker"]["enabled"]

    @property
    def reranker_model(self) -> str:
        return self.raw["reranker"]["model"]

    @property
    def reranker_top_n(self) -> int:
        return self.raw["reranker"]["top_n"]

    @property
    def chunking_strategy(self) -> str:
        return self.raw["chunking"]["strategy"]

    @property
    def chunk_size(self) -> int:
        return self.raw["chunking"]["chunk_size"]

    @property
    def chunk_overlap(self) -> int:
        return self.raw["chunking"]["chunk_overlap"]

    @property
    def vector_top_k(self) -> int:
        return self.raw["retrieval"]["vector_top_k"]

    @property
    def hybrid_search(self) -> bool:
        return self.raw["retrieval"]["hybrid_search"]

    @property
    def bm25_weight(self) -> float:
        return self.raw["retrieval"]["bm25_weight"]

    @property
    def vector_weight(self) -> float:
        return self.raw["retrieval"]["vector_weight"]

    @property
    def multi_query(self) -> bool:
        return self.raw["retrieval"]["multi_query"]

    @property
    def parent_document_retrieval(self) -> bool:
        return self.raw["retrieval"]["parent_document_retrieval"]

    @property
    def persist_directory(self) -> str:
        return str(ROOT_DIR / self.raw["vectorstore"]["persist_directory"])

    @property
    def collection_name(self) -> str:
        return self.raw["vectorstore"]["collection_name"]

    @property
    def papers_dir(self) -> str:
        path = ROOT_DIR / self.raw["paths"]["papers_dir"]
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    @property
    def app_title(self) -> str:
        return self.raw["app"]["title"]


def load_settings() -> Settings:
    return Settings(raw=_load_yaml(CONFIG_PATH))


settings = load_settings()
