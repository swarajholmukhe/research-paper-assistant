# Research Paper Intelligence Assistant

A development-stage / portfolio RAG project demonstrating modern retrieval
techniques (hybrid search, multi-query retrieval, cross-encoder reranking,
semantic chunking, citation-aware answers) over a collection of research
papers you upload.

## Quick start (VS Code terminal)

```bash
# 1. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure your LLM provider
cp .env.example .env
# edit .env and add OPENAI_API_KEY if using provider: "openai" in config/config.yaml
# (or install Ollama + `ollama pull llama3` if using provider: "ollama")

# 4. Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`. Upload PDFs in the sidebar, then
ask questions in the Chat tab.

## Switching LLM / embedding providers

Edit `config/config.yaml`:

```yaml
llm:
  provider: "openai"      # or "ollama"
  model: "gpt-4o-mini"    # OpenAI model name
  ollama_model: "llama3"  # or "mistral" — used when provider: "ollama"
```

No code changes needed — `rag/generator.py` reads this file at runtime.

## Project structure

```
research-paper-assistant/
├── app.py                    # Streamlit UI (entry point)
├── config/
│   ├── config.yaml           # all tunables: LLM, embeddings, chunking, retrieval
│   └── settings.py           # typed settings loader
├── rag/
│   ├── loaders.py            # PyMuPDF PDF -> per-page Documents
│   ├── metadata.py           # title/authors/year/abstract extraction
│   ├── chunking.py           # semantic chunking (+ recursive fallback)
│   ├── embeddings.py         # embedding model factory
│   ├── vectorstore.py        # ChromaDB add/delete/rebuild
│   ├── retriever.py          # hybrid (vector+BM25), multi-query, parent-doc, filters
│   ├── reranker.py           # cross-encoder reranking (bge-reranker-large)
│   ├── prompts.py            # all prompt templates
│   ├── chains.py             # end-to-end QA pipeline
│   ├── memory.py             # conversation memory + follow-up query rewriting
│   ├── generator.py          # LLM factory + context/citation formatting
│   ├── summarizer.py         # short/detailed summary, contributions, limitations
│   ├── comparator.py         # cross-paper comparison
│   └── lit_review.py         # literature review generator
├── utils/
│   └── citation.py           # citation markdown formatting
├── evaluation/
│   └── ragas_eval.py         # RAGAS faithfulness/relevancy/precision/recall harness
├── database/chroma/          # persisted vector DB (created at runtime)
├── data/papers/               # uploaded PDFs are copied here
└── requirements.txt
```

## Notes

- **First run will download models.** The default embedding model
  (`BAAI/bge-large-en-v1.5`) and reranker (`BAAI/bge-reranker-large`) are
  pulled from Hugging Face the first time you run the app — this can take
  a few minutes and a few GB of disk.
- **Hybrid search, multi-query, and reranking** are all toggleable in
  `config/config.yaml` if you want to isolate a single technique for a
  demo or for the RAGAS evaluation.
- **Evaluation**: fill in real question/ground-truth pairs in
  `evaluation/ragas_eval.py`, then run:
  ```bash
  python -m evaluation.ragas_eval
  ```
- This is intentionally a single-machine, no-auth, no-Docker learning
  project — see the original scope doc for what's excluded (Docker, K8s,
  cloud deployment, auth, CI/CD, etc.) and why.
