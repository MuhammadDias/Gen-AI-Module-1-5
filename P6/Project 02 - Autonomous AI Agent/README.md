# Project 02 - Autonomous AI Agent

LangGraph ReAct agent · tools (calculator, python_repl, mock web_search, get_datetime, save_note) ·
persistent memory · FastAPI SSE backend · Streamlit frontend.

```
Project 02 - Autonomous AI Agent/
    backend/
        main.py      ← FastAPI app (/agent/query, /agent/query/stream, notes, history, /health)
        agent.py     ← LangGraph ReAct agent
        tools.py     ← Tool implementations
        memory.py    ← SQLite session persistence (notes + interaction log)
        models.py    ← Pydantic request/response models
    frontend/
        app.py       ← Streamlit UI
    data/sessions.db ← auto-created, git-ignored
```

## Run (from this folder)

```powershell
# Terminal 1 - backend
uvicorn backend.main:app --reload --port 8000
# Terminal 2 - frontend
streamlit run frontend/app.py
```
Frontend: http://localhost:8501 · API docs: http://localhost:8000/docs

## Changes from the book
- Anthropic `messages.create(tools=...)` → OpenRouter `chat.completions.create(tools=...)`. The book's
  `TOOL_SCHEMAS` are already in OpenAI function format. The graph keeps the book's
  `tool_use`/`tool_result` blocks, and `to_openai_messages()` converts them for each call.
- `python_repl` runs `sys.executable` (the book's `python3` does not exist on Windows).
- `memory.py` / `models.py` are listed in the book but not printed. They are implemented here: notes are
  also written to SQLite, and each query is logged in a background task.
- `/agent/query` runs the graph in a thread, and the stream reports LLM errors as a `done` event.
