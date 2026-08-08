"""
Semantic chunking (LangChain SemanticChunker) with a recursive
character-splitter fallback for speed / when embeddings aren't loaded yet.
"""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import settings


def chunk_documents(
    pages: list[Document],
    paper_metadata: dict,
    embeddings=None,
) -> list[Document]:
    """
    Split page-level Documents into chunks, attaching paper-level metadata
    (title, authors, year) plus the originating page number to every chunk.
    """
    strategy = settings.chunking_strategy

    if strategy == "semantic" and embeddings is not None:
        chunks = _semantic_chunk(pages, embeddings)
    else:
        chunks = _recursive_chunk(pages)

    for i, chunk in enumerate(chunks):
        chunk.metadata.update(
            {
                "title": paper_metadata.get("title"),
                "authors": paper_metadata.get("authors"),
                "year": paper_metadata.get("year"),
                "source": paper_metadata.get("source"),
                "chunk_id": f"{paper_metadata.get('source')}::{i}",
            }
        )
    return chunks


def _recursive_chunk(pages: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(pages)


def _semantic_chunk(pages: list[Document], embeddings) -> list[Document]:
    try:
        from langchain_experimental.text_splitter import SemanticChunker

        splitter = SemanticChunker(
            embeddings,
            breakpoint_threshold_type=settings.raw["chunking"]["semantic_breakpoint_type"],
        )
        return splitter.split_documents(pages)
    except Exception:
        # SemanticChunker can be slow/fragile on odd inputs; fall back safely
        return _recursive_chunk(pages)
