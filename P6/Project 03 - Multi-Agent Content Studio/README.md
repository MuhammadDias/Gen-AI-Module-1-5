# Project 03 - Multi-Agent Content Studio

CrewAI pipeline (Researcher → Writer → Editor → SEO) · async job queue · SSE progress · Streamlit UI.

```
Project 03 - Multi-Agent Content Studio/
    backend/
        main.py     ← FastAPI app with job queue (/jobs, /jobs/{id}, /jobs/{id}/stream, /health)
        crew.py     ← CrewAI agents, tasks, crew
        tools.py    ← Custom CrewAI tools (word count, SEO analyser, mock research)
        jobs.py     ← Async job manager
    frontend/
        app.py      ← Streamlit UI
```

## Run (from this folder)

```powershell
uvicorn backend.main:app --reload --port 8000   # Terminal 1
streamlit run frontend/app.py                   # Terminal 2 → http://localhost:8501
```

A full run makes roughly 8–20 LLM calls (4 agents plus tool iterations). On the OpenRouter free tier
(50 requests/day), that is only a few articles per day.

## Changes from the book
- `langchain_openai.ChatOpenAI(model="gpt-4o")` → `crewai.LLM(model="openai/<LLM_MODEL>", base_url=OpenRouter)`.
- The requested `model` is now passed into `ContentBrief` (the book accepts it but never uses it).
