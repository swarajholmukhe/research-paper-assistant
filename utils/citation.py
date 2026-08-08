"""Small helpers for rendering citations consistently in the UI."""
from __future__ import annotations


def format_citation_line(citation: dict) -> str:
    title = citation.get("title", "Unknown Paper")
    page = citation.get("page", "?")
    return f"**{title}** — page {page}"


def format_citations_markdown(citations: list[dict]) -> str:
    if not citations:
        return ""
    lines = [f"- {format_citation_line(c)}" for c in citations]
    return "**Sources:**\n" + "\n".join(lines)
