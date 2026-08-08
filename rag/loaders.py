"""
PDF loading via PyMuPDF. Returns one LangChain Document per page so that
page numbers survive into the chunk metadata.
"""
from __future__ import annotations

from pathlib import Path

import fitz  # PyMuPDF
from langchain_core.documents import Document


def load_pdf_pages(pdf_path: str) -> list[Document]:
    """Load a single PDF and return one Document per page."""
    path = Path(pdf_path)
    docs: list[Document] = []

    with fitz.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text("text")
            if not text.strip():
                continue
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": path.name,
                        "page": page_num,
                        "total_pages": pdf.page_count,
                    },
                )
            )
    return docs


def load_all_pdfs(papers_dir: str) -> dict[str, list[Document]]:
    """Load every PDF in a directory. Returns {filename: [Document, ...]}."""
    results: dict[str, list[Document]] = {}
    for pdf_file in sorted(Path(papers_dir).glob("*.pdf")):
        results[pdf_file.name] = load_pdf_pages(str(pdf_file))
    return results
