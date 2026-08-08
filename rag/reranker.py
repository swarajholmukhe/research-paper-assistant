"""
Cross-encoder reranking (BAAI/bge-reranker-large) over the candidate
chunks returned by the retriever, keeping only the top-N most relevant.
"""
from __future__ import annotations

from functools import lru_cache

from langchain_core.documents import Document

from config.settings import settings


@lru_cache(maxsize=1)
def _get_cross_encoder():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(settings.reranker_model)


def rerank(query: str, docs: list[Document], top_n: int | None = None) -> list[Document]:
    if not settings.reranker_enabled or not docs:
        return docs[: top_n or settings.reranker_top_n]

    top_n = top_n or settings.reranker_top_n
    model = _get_cross_encoder()

    pairs = [[query, doc.page_content] for doc in docs]
    scores = model.predict(pairs)

    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in ranked[:top_n]]
