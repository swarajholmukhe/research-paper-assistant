"""
Per-paper summarization: short summary, detailed summary, key
contributions, limitations. Uses the paper's full extracted text (joined
pages), truncated to stay within context limits.
"""
from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser

from rag.generator import get_llm
from rag.prompts import (
    SHORT_SUMMARY_PROMPT,
    DETAILED_SUMMARY_PROMPT,
    KEY_CONTRIBUTIONS_PROMPT,
    LIMITATIONS_PROMPT,
)

MAX_CHARS = 12000  # crude context guard; swap for a token-based truncation if needed


def _joined_text(pages) -> str:
    return "\n\n".join(p.page_content for p in pages)[:MAX_CHARS]


def summarize_paper(pages, title: str) -> dict:
    llm = get_llm()
    content = _joined_text(pages)

    short_chain = SHORT_SUMMARY_PROMPT | llm | StrOutputParser()
    detailed_chain = DETAILED_SUMMARY_PROMPT | llm | StrOutputParser()
    contributions_chain = KEY_CONTRIBUTIONS_PROMPT | llm | StrOutputParser()
    limitations_chain = LIMITATIONS_PROMPT | llm | StrOutputParser()

    inputs = {"title": title, "content": content}

    return {
        "short_summary": short_chain.invoke(inputs),
        "detailed_summary": detailed_chain.invoke(inputs),
        "key_contributions": contributions_chain.invoke(inputs),
        "limitations": limitations_chain.invoke(inputs),
    }
