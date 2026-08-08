"""
Research Paper Intelligence Assistant - Streamlit entry point.

Run with:
    streamlit run app.py
"""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from config.settings import settings
from rag.chains import answer_question
from rag.chunking import chunk_documents
from rag.comparator import compare_papers
from rag.embeddings import get_embeddings
from rag.lit_review import generate_literature_review
from rag.loaders import load_pdf_pages
from rag.memory import ConversationMemory
from rag.metadata import extract_metadata_heuristic
from rag.summarizer import summarize_paper
from rag.vectorstore import add_chunks, delete_paper, get_vectorstore, list_indexed_sources, rebuild_vectorstore
from utils.citation import format_citations_markdown

st.set_page_config(page_title=settings.app_title, layout="wide")

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "memory" not in st.session_state:
    st.session_state.memory = ConversationMemory()
if "chat_log" not in st.session_state:
    st.session_state.chat_log = []  # [{"role": ..., "content": ..., "citations": [...]}]
if "papers" not in st.session_state:
    # {filename: {"pages": [...], "metadata": {...}}}
    st.session_state.papers = {}


def _ingest_pdf(uploaded_file) -> None:
    papers_dir = Path(settings.papers_dir)
    dest = papers_dir / uploaded_file.name
    dest.write_bytes(uploaded_file.getbuffer())

    pages = load_pdf_pages(str(dest))
    metadata = extract_metadata_heuristic(pages, uploaded_file.name)

    embeddings = get_embeddings() if settings.chunking_strategy == "semantic" else None
    chunks = chunk_documents(pages, metadata, embeddings=embeddings)
    add_chunks(chunks)

    st.session_state.papers[uploaded_file.name] = {"pages": pages, "metadata": metadata}


# ---------------------------------------------------------------------------
# Sidebar - document management
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("📄 Papers")

    uploads = st.file_uploader(
        "Upload research papers (PDF)", type=["pdf"], accept_multiple_files=True
    )
    if uploads:
        for f in uploads:
            if f.name not in st.session_state.papers:
                with st.spinner(f"Ingesting {f.name}..."):
                    _ingest_pdf(f)
        st.success(f"Ingested {len(uploads)} file(s).")

    indexed = list_indexed_sources()
    if indexed:
        st.subheader("Indexed papers")
        for name in indexed:
            col1, col2 = st.columns([4, 1])
            col1.write(name)
            if col2.button("🗑️", key=f"del_{name}"):
                delete_paper(name)
                st.session_state.papers.pop(name, None)
                st.rerun()
    else:
        st.caption("No papers indexed yet.")

    if st.button("🔄 Rebuild vector database"):
        rebuild_vectorstore()
        st.session_state.papers = {}
        st.success("Vector database cleared. Re-upload papers to re-index.")

    st.divider()
    st.caption(f"LLM: `{settings.llm_provider}` / embeddings: `{settings.embedding_provider}`")

    st.subheader("Filter search by")
    authors = sorted({p["metadata"]["authors"] for p in st.session_state.papers.values()})
    years = sorted({p["metadata"]["year"] for p in st.session_state.papers.values()})
    titles = sorted({p["metadata"]["title"] for p in st.session_state.papers.values()})

    filter_author = st.selectbox("Author", ["(any)"] + authors)
    filter_year = st.selectbox("Year", ["(any)"] + years)
    filter_title = st.selectbox("Paper title", ["(any)"] + titles)

    filter_author = None if filter_author == "(any)" else filter_author
    filter_year = None if filter_year == "(any)" else filter_year
    filter_title = None if filter_title == "(any)" else filter_title


# ---------------------------------------------------------------------------
# Main tabs
# ---------------------------------------------------------------------------
tab_chat, tab_summaries, tab_compare, tab_litreview = st.tabs(
    ["💬 Chat", "📝 Summaries", "⚖️ Compare Papers", "📚 Literature Review"]
)

# --- Chat tab ---------------------------------------------------------------
with tab_chat:
    st.subheader(settings.app_title)

    for turn in st.session_state.chat_log:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn.get("citations"):
                st.markdown(format_citations_markdown(turn["citations"]))

    question = st.chat_input("Ask a question about your uploaded papers...")
    if question:
        if not list_indexed_sources():
            st.warning("Upload at least one paper first.")
        else:
            st.session_state.chat_log.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            all_pages_by_source = {
                name: data["pages"] for name, data in st.session_state.papers.items()
            }

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    result = answer_question(
                        question,
                        st.session_state.memory,
                        author=filter_author,
                        year=filter_year,
                        title=filter_title,
                        all_pages_by_source=all_pages_by_source,
                    )
                st.markdown(result["answer"])
                st.markdown(format_citations_markdown(result["citations"]))

            st.session_state.chat_log.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "citations": result["citations"],
                }
            )

# --- Summaries tab -----------------------------------------------------------
with tab_summaries:
    st.subheader("Paper Summaries")
    if not st.session_state.papers:
        st.caption("Upload papers to generate summaries.")
    else:
        selected = st.selectbox("Choose a paper", list(st.session_state.papers.keys()))
        if selected and st.button("Generate summary"):
            data = st.session_state.papers[selected]
            with st.spinner("Summarizing..."):
                summary = summarize_paper(data["pages"], data["metadata"]["title"])
            st.markdown("### Short Summary")
            st.write(summary["short_summary"])
            st.markdown("### Detailed Summary")
            st.write(summary["detailed_summary"])
            st.markdown("### Key Contributions")
            st.write(summary["key_contributions"])
            st.markdown("### Limitations")
            st.write(summary["limitations"])

# --- Compare tab --------------------------------------------------------------
with tab_compare:
    st.subheader("Cross-Paper Comparison")
    if len(st.session_state.papers) < 2:
        st.caption("Upload at least two papers to compare.")
    else:
        chosen = st.multiselect(
            "Choose papers to compare", list(st.session_state.papers.keys())
        )
        if len(chosen) >= 2 and st.button("Compare"):
            papers = {
                st.session_state.papers[name]["metadata"]["title"]: st.session_state.papers[name]["pages"]
                for name in chosen
            }
            with st.spinner("Comparing papers..."):
                comparison = compare_papers(papers)
            st.markdown(comparison)

# --- Literature review tab -----------------------------------------------------
with tab_litreview:
    st.subheader("Literature Review Generator")
    if not st.session_state.papers:
        st.caption("Upload papers to generate a literature review.")
    else:
        topic = st.text_input("Review topic / focus", value="")
        chosen = st.multiselect(
            "Papers to include", list(st.session_state.papers.keys()),
            default=list(st.session_state.papers.keys()),
        )
        if topic and chosen and st.button("Generate literature review"):
            summaries = {}
            with st.spinner("Summarizing each paper..."):
                for name in chosen:
                    data = st.session_state.papers[name]
                    s = summarize_paper(data["pages"], data["metadata"]["title"])
                    summaries[data["metadata"]["title"]] = s["detailed_summary"]

            with st.spinner("Writing literature review..."):
                review = generate_literature_review(topic, summaries)
            st.markdown(review)
