"""
Thin wrapper around ChromaDB for adding, deleting, and rebuilding the
paper collection.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config.settings import settings
from rag.embeddings import get_embeddings


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=settings.persist_directory,
    )


def add_chunks(chunks: list[Document]) -> None:
    if not chunks:
        return
    store = get_vectorstore()
    ids = [c.metadata["chunk_id"] for c in chunks]
    store.add_documents(chunks, ids=ids)


def delete_paper(filename: str) -> None:
    """Delete every chunk belonging to a given source PDF filename."""
    store = get_vectorstore()
    store._collection.delete(where={"source": filename})


def rebuild_vectorstore() -> None:
    """Wipe the persisted Chroma DB. Caller is responsible for re-ingesting."""
    persist_dir = Path(settings.persist_directory)
    if persist_dir.exists():
        shutil.rmtree(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)


def list_indexed_sources() -> list[str]:
    store = get_vectorstore()
    data = store._collection.get(include=["metadatas"])
    sources = {m.get("source") for m in data.get("metadatas", []) if m}
    return sorted(s for s in sources if s)
