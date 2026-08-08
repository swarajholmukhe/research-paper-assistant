"""
End-to-end RAG chain: query rewriting -> retrieval (hybrid + multi-query)
-> parent-document expansion (optional) -> reranking -> prompt -> LLM ->
citation-annotated answer.
"""
from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser

from rag.generator import get_llm, format_context, format_citations
from rag.memory import ConversationMemory, rewrite_query_if_followup
from rag.prompts import QA_PROMPT
from rag.reranker import rerank
from rag.retriever import multi_query_retrieve, parent_document_retrieve


def answer_question(
    question: str,
    memory: ConversationMemory,
    author: str | None = None,
    year: str | None = None,
    title: str | None = None,
    all_pages_by_source: dict | None = None,
) -> dict:
    llm = get_llm()

    standalone_question = rewrite_query_if_followup(question, memory, llm)

    candidates = multi_query_retrieve(
        standalone_question, llm, author=author, year=year, title=title
    )

    if all_pages_by_source:
        candidates = parent_document_retrieve(candidates, all_pages_by_source)

    top_docs = rerank(standalone_question, candidates)

    context = format_context(top_docs)
    chain = QA_PROMPT | llm | StrOutputParser()

    answer = chain.invoke(
        {
            "chat_history": memory.as_text(),
            "context": context,
            "question": standalone_question,
        }
    )

    memory.add("user", question)
    memory.add("assistant", answer)

    return {
        "answer": answer,
        "citations": format_citations(top_docs),
        "standalone_question": standalone_question,
    }
