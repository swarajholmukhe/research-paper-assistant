"""
Generate a structured literature review from per-paper summaries.
"""
from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser

from rag.generator import get_llm
from rag.prompts import LIT_REVIEW_PROMPT


def generate_literature_review(topic: str, paper_summaries: dict[str, str]) -> str:
    """
    paper_summaries: {title: detailed_summary_text}
    """
    llm = get_llm()

    summaries_block = "\n\n".join(
        f"### {title}\n{summary}" for title, summary in paper_summaries.items()
    )

    chain = LIT_REVIEW_PROMPT | llm | StrOutputParser()
    return chain.invoke({"topic": topic, "summaries": summaries_block})
