"""
Heuristic + LLM-assisted metadata extraction for research papers.

Heuristics handle the common case cheaply (no LLM call). If they fail to
find a field, `extract_metadata_llm` can be used as a fallback for a more
robust (but slower / costs tokens) extraction.
"""
from __future__ import annotations

import re

from langchain_core.documents import Document

YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
ABSTRACT_RE = re.compile(r"abstract[:\s]*\n?(.*?)(?:\n\s*\n|\d\.\s*introduction|keywords)",
                          re.IGNORECASE | re.DOTALL)


def _first_page_text(pages: list[Document]) -> str:
    return pages[0].page_content if pages else ""


def extract_metadata_heuristic(pages: list[Document], filename: str) -> dict:
    """Cheap, regex/rule-based extraction from the first page of a paper."""
    text = _first_page_text(pages)
    lines = [l.strip() for l in text.splitlines() if l.strip()]

    title = lines[0] if lines else filename
    # Authors are usually the 2nd-3rd non-empty line before the abstract
    authors = lines[1] if len(lines) > 1 else "Unknown"

    year_match = YEAR_RE.search(text)
    year = year_match.group(0) if year_match else "Unknown"

    abstract_match = ABSTRACT_RE.search(text)
    abstract = abstract_match.group(1).strip().replace("\n", " ") if abstract_match else ""

    return {
        "title": title,
        "authors": authors,
        "year": year,
        "abstract": abstract[:1000],
        "source": filename,
    }


def extract_metadata_llm(pages: list[Document], filename: str, llm) -> dict:
    """
    More robust extraction using the configured LLM. Falls back to the
    heuristic result for any field the LLM can't confidently fill in.
    """
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import JsonOutputParser

    heuristic = extract_metadata_heuristic(pages, filename)
    first_page = _first_page_text(pages)[:3000]

    prompt = ChatPromptTemplate.from_template(
        "Extract the following metadata from this research paper's first page.\n"
        "Return ONLY valid JSON with keys: title, authors, year, abstract.\n"
        "If a field is not confidently determinable, use an empty string.\n\n"
        "PAPER TEXT:\n{text}\n"
    )
    chain = prompt | llm | JsonOutputParser()

    try:
        result = chain.invoke({"text": first_page})
        for key in ("title", "authors", "year", "abstract"):
            if result.get(key):
                heuristic[key] = result[key]
    except Exception:
        # Fall back silently to heuristic metadata if the LLM/parsing fails
        pass

    return heuristic
