"""
Compare two or more papers on methodology, dataset, results, advantages,
and limitations.
"""
from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser

from rag.generator import get_llm
from rag.prompts import COMPARISON_PROMPT

MAX_CHARS_PER_PAPER = 6000


def compare_papers(papers: dict[str, list]) -> str:
    """
    papers: {title: [Document, ...pages...]}
    """
    llm = get_llm()

    sections = []
    for title, pages in papers.items():
        text = "\n\n".join(p.page_content for p in pages)[:MAX_CHARS_PER_PAPER]
        sections.append(f"### {title}\n{text}")

    papers_content = "\n\n".join(sections)

    chain = COMPARISON_PROMPT | llm | StrOutputParser()
    return chain.invoke({"papers_content": papers_content})
