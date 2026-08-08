"""
LLM factory. Reads config/config.yaml to decide which provider/model to
instantiate, so switching between OpenAI / Llama 3 / Mistral is a one-line
config change (no code edits needed).
"""
from __future__ import annotations

from functools import lru_cache

from config.settings import settings


@lru_cache(maxsize=1)
def get_llm():
    provider = settings.llm_provider

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=settings.llm_model, temperature=settings.llm_temperature)

    if provider == "ollama":
        # Serves both Llama 3 and Mistral -- just change config.yaml's
        # `llm.ollama_model` to "llama3" or "mistral". Requires Ollama
        # running locally (https://ollama.com) with the model pulled, e.g.
        #   ollama pull llama3
        from langchain_community.chat_models import ChatOllama

        return ChatOllama(model=settings.ollama_model, temperature=settings.llm_temperature)

    raise ValueError(f"Unknown LLM provider: {provider}")


def format_context(docs) -> str:
    """Format retrieved chunks into a citation-friendly context block."""
    blocks = []
    for doc in docs:
        title = doc.metadata.get("title", "Unknown Paper")
        page = doc.metadata.get("page", "?")
        blocks.append(f"[{title}, page {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def format_citations(docs) -> list[dict]:
    """Return de-duplicated (title, page) citation dicts for the UI."""
    seen = set()
    citations = []
    for doc in docs:
        title = doc.metadata.get("title", "Unknown Paper")
        page = doc.metadata.get("page", "?")
        key = (title, page)
        if key in seen:
            continue
        seen.add(key)
        citations.append({"title": title, "page": page, "source": doc.metadata.get("source")})
    return citations
