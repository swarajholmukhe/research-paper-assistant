"""
Embedding model factory. Defaults to BAAI/bge-large-en-v1.5 via
sentence-transformers (local, no API key needed). OpenAI embeddings are
also supported if you'd rather not download a local model.
"""
from __future__ import annotations

from functools import lru_cache

from config.settings import settings


@lru_cache(maxsize=1)
def get_embeddings():
    provider = settings.embedding_provider

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model="text-embedding-3-large")

    if provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        # bge models recommend a query instruction prefix for best results
        encode_kwargs = {"normalize_embeddings": True}
        return HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            encode_kwargs=encode_kwargs,
        )

    raise ValueError(f"Unknown embedding provider: {provider}")
