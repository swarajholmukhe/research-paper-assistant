"""
Retrieval layer.

- Dense (vector) retrieval always available via Chroma.
- Optional BM25 hybrid search, merged by weighted score.
- Optional MultiQueryRetriever (LLM rewrites the question into several
  queries, results are unioned).
- Optional ParentDocumentRetriever for returning larger surrounding
  context around a highly relevant chunk.
- Metadata filtering by author / year / paper title.
"""
from __future__ import annotations

from langchain_core.documents import Document

from config.settings import settings
from rag.vectorstore import get_vectorstore


def _build_metadata_filter(author: str | None, year: str | None, title: str | None) -> dict | None:
    clauses = []
    if author:
        clauses.append({"authors": {"$eq": author}})
    if year:
        clauses.append({"year": {"$eq": year}})
    if title:
        clauses.append({"title": {"$eq": title}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def vector_retrieve(
    query: str,
    k: int | None = None,
    author: str | None = None,
    year: str | None = None,
    title: str | None = None,
) -> list[Document]:
    store = get_vectorstore()
    where = _build_metadata_filter(author, year, title)
    k = k or settings.vector_top_k
    if where:
        return store.similarity_search(query, k=k, filter=where)
    return store.similarity_search(query, k=k)


def _bm25_retrieve(query: str, all_docs: list[Document], k: int) -> list[Document]:
    from rank_bm25 import BM25Okapi

    if not all_docs:
        return []
    tokenized_corpus = [d.page_content.lower().split() for d in all_docs]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(query.lower().split())
    ranked = sorted(zip(all_docs, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in ranked[:k]]


def hybrid_retrieve(
    query: str,
    k: int | None = None,
    author: str | None = None,
    year: str | None = None,
    title: str | None = None,
) -> list[Document]:
    """Combine vector search + BM25 over the vector-search candidate pool."""
    k = k or settings.vector_top_k

    vector_docs = vector_retrieve(query, k=k, author=author, year=year, title=title)
    if not settings.hybrid_search:
        return vector_docs

    bm25_docs = _bm25_retrieve(query, vector_docs, k=k)

    # merge, weighting by rank position (simple, dependency-free RRF-style merge)
    scores: dict[str, float] = {}
    docs_by_id: dict[str, Document] = {}

    for rank, doc in enumerate(vector_docs):
        cid = doc.metadata.get("chunk_id", doc.page_content[:50])
        scores[cid] = scores.get(cid, 0) + settings.vector_weight * (1.0 / (rank + 1))
        docs_by_id[cid] = doc

    for rank, doc in enumerate(bm25_docs):
        cid = doc.metadata.get("chunk_id", doc.page_content[:50])
        scores[cid] = scores.get(cid, 0) + settings.bm25_weight * (1.0 / (rank + 1))
        docs_by_id[cid] = doc

    ranked_ids = sorted(scores, key=scores.get, reverse=True)
    return [docs_by_id[cid] for cid in ranked_ids[:k]]


def multi_query_retrieve(query: str, llm, k: int | None = None, **filters) -> list[Document]:
    """
    Ask the LLM to generate several rephrasings of the question, retrieve
    for each, and union/deduplicate the results.
    """
    if not settings.multi_query:
        return hybrid_retrieve(query, k=k, **filters)

    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    prompt = ChatPromptTemplate.from_template(
        "Generate 3 different rephrasings of this question to improve "
        "document retrieval. Return one per line, no numbering.\n\n"
        "Question: {question}"
    )
    chain = prompt | llm | StrOutputParser()

    try:
        raw = chain.invoke({"question": query})
        variants = [q.strip() for q in raw.splitlines() if q.strip()]
    except Exception:
        variants = []

    all_queries = [query] + variants
    seen: dict[str, Document] = {}
    for q in all_queries:
        for doc in hybrid_retrieve(q, k=k, **filters):
            cid = doc.metadata.get("chunk_id", doc.page_content[:50])
            seen[cid] = doc
    return list(seen.values())


def parent_document_retrieve(chunks: list[Document], all_pages_by_source: dict[str, list[Document]]) -> list[Document]:
    """
    Given retrieved chunks, expand each to its full source page for extra
    surrounding context (a lightweight stand-in for LangChain's
    ParentDocumentRetriever, which needs a separate parent docstore).
    """
    if not settings.parent_document_retrieval:
        return chunks

    expanded: list[Document] = []
    seen_pages = set()
    for chunk in chunks:
        source = chunk.metadata.get("source")
        page = chunk.metadata.get("page")
        key = (source, page)
        if key in seen_pages:
            continue
        seen_pages.add(key)

        pages = all_pages_by_source.get(source, [])
        match = next((p for p in pages if p.metadata.get("page") == page), None)
        expanded.append(match if match else chunk)
    return expanded
