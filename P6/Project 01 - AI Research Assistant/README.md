# Project 01 - AI Research Assistant

RAG over uploaded documents · streaming answers with inline `[Source N]` citations · Streamlit UI.

```
Project 01 - AI Research Assistant/
    app.py              ← Streamlit entry point
    src/
        ingestion.py    ← PDF/text loading and chunking
        indexer.py      ← ChromaDB index management
        retriever.py    ← Semantic search
        generator.py    ← RAG prompt + streaming (OpenRouter)
        citations.py    ← Citation extraction and formatting
    data/chroma_db/     ← Persistent vector store (auto-created, git-ignored)
    requirements.txt
```

## Run

```powershell
cd "P6\Project 01 - AI Research Assistant"
pip install -r requirements.txt
streamlit run app.py        # http://localhost:8501 → upload a PDF → ask a question
```

`python-dotenv` finds the repo-root `.env` (needs `OPEN_ROUTER_API_KEY`). Run from this folder so
`data/chroma_db` is created here.

## Changes from the book
- Anthropic chat + OpenAI embeddings → OpenRouter (`LLM_MODEL`, `openai/text-embedding-3-small`).
- Uploads are saved under their original filename (the book's `NamedTemporaryFile` stored `tmpXXXX.pdf`
  as the source, so the file was re-indexed on every rerun).
- `temperature` is now actually sent to the API.
