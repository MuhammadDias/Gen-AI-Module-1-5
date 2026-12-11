"""Module 19 exercises - extends the genai-backend app from 19.2-19.9.

python module_19_exercises.py                       -> local tests with a fake LLM client
python module_19_exercises.py --run-api-exercises   -> same endpoints against OpenRouter
uvicorn module_19_exercises:app --port 8000          -> serve the extended app
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

BACKEND_DIR = Path(__file__).resolve().parents[1] / "genai-backend"
sys.path.insert(0, str(BACKEND_DIR))

from fastapi import BackgroundTasks, Depends, FastAPI, Request  # noqa: E402
from prometheus_client import CollectorRegistry, Counter  # noqa: E402
from prometheus_fastapi_instrumentator import Instrumentator  # noqa: E402

from src import main as backend_main  # noqa: E402
from src.config import EMBEDDING_MODEL  # noqa: E402
from src.middleware.auth import verify_api_key  # noqa: E402
from src.models.requests import ChatRequest, EmbedRequest, RAGRequest  # noqa: E402
from src.models.responses import ChatResponse, RAGResponse  # noqa: E402
from src.routers import chat as chat_router  # noqa: E402
from src.routers import rag as rag_router  # noqa: E402


# Exercise 2: SQLite-backed ConversationStore
class ConversationStore:
    def __init__(self, db_path: str) -> None:
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._lock = threading.Lock()
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS conversation (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   session_id TEXT NOT NULL,
                   role TEXT NOT NULL,
                   content TEXT NOT NULL,
                   source TEXT NOT NULL,
                   ts REAL NOT NULL)"""
        )
        self._conn.commit()

    def add(self, session_id: str, role: str, content: str, source: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO conversation (session_id, role, content, source, ts) VALUES (?,?,?,?,?)",
                (session_id, role, content, source, time.time()),
            )
            self._conn.commit()

    def history(self, session_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, content, source, ts FROM conversation WHERE session_id=? ORDER BY id",
                (session_id,),
            ).fetchall()
        return [{"role": r[0], "content": r[1], "source": r[2], "timestamp": r[3]} for r in rows]


def build_exercise_app(lifespan=None, db_path: str | None = None) -> FastAPI:
    app = FastAPI(title="GenAI Backend - Module 19 exercises", lifespan=lifespan or backend_main.lifespan)
    store = ConversationStore(db_path or str(Path(tempfile.gettempdir()) / "m19_conversations.db"))
    app.state.store = store

    # Exercise 3: Prometheus metrics (own registry per app so several apps can live in one process)
    registry = CollectorRegistry()
    llm_tokens_total = Counter(
        "llm_tokens_total", "LLM tokens consumed", ["model", "kind"], registry=registry
    )
    Instrumentator(registry=registry).instrument(app).expose(app, endpoint="/metrics")

    # Exercise 1: /v1/embed (EmbedRequest already caps texts at 100 items -> 422 above that)
    @app.post("/v1/embed")
    async def embed(request: EmbedRequest, req: Request, api_key: str = Depends(verify_api_key)) -> dict:
        response = await req.app.state.openai.embeddings.create(model=request.model, input=request.texts)
        vectors = [e.embedding for e in sorted(response.data, key=lambda x: x.index)]
        return {"model": request.model, "count": len(vectors), "dimensions": len(vectors[0]), "embeddings": vectors}

    # Exercise 2: chat + RAG persist session history; GET /v1/sessions/{session_id}
    # These routes are registered before the backend routers, so they take precedence for the same paths.
    @app.post("/v1/chat", response_model=ChatResponse)
    async def chat(
        request: ChatRequest,
        req: Request,
        background_tasks: BackgroundTasks,
        api_key: str = Depends(verify_api_key),
    ) -> ChatResponse:
        result = await chat_router.chat(request, req, background_tasks, api_key)
        llm_tokens_total.labels(request.model, "input").inc(result.input_tokens)
        llm_tokens_total.labels(request.model, "output").inc(result.output_tokens)
        if request.session_id:
            store.add(request.session_id, "user", request.messages[-1].content, "chat")
            store.add(request.session_id, "assistant", result.response, "chat")
        return result

    @app.post("/v1/rag/query", response_model=RAGResponse)
    async def rag_query(request: RAGRequest, req: Request) -> RAGResponse:
        result = await rag_router.rag_query(request, req)
        if request.session_id:
            store.add(request.session_id, "user", request.query, "rag")
            store.add(request.session_id, "assistant", result.answer, "rag")
        return result

    @app.get("/v1/sessions/{session_id}")
    async def get_session(session_id: str, api_key: str = Depends(verify_api_key)) -> dict:
        messages = store.history(session_id)
        return {"session_id": session_id, "message_count": len(messages), "messages": messages}

    app.include_router(chat_router.router, prefix="/v1", tags=["chat"])  # provides /v1/chat/stream
    app.include_router(rag_router.router, prefix="/v1", tags=["rag"])  # provides /v1/rag/index
    return app


app = build_exercise_app()


# Exercise 4: streaming integration tests with httpx.AsyncClient
def parse_sse(body: str) -> list[dict]:
    """Validate SSE framing ("data: <json>\\n\\n") and return the decoded events."""
    if not body.endswith("\n\n"):
        raise AssertionError("SSE stream must end with a blank line")
    events = []
    for block in body.split("\n\n")[:-1]:
        if not block.startswith("data: "):
            raise AssertionError(f"Invalid SSE line: {block!r}")
        events.append(json.loads(block[len("data: "):]))
    return events


async def check_streaming_endpoint(test_app: FastAPI) -> list[dict]:
    import httpx

    async with test_app.router.lifespan_context(test_app):  # ASGITransport does not run the lifespan itself
        transport = httpx.ASGITransport(app=test_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test", timeout=120) as client:
            async with client.stream(
                "POST",
                "/v1/chat/stream",
                headers={"X-API-Key": "dev-key-123"},
                json={"messages": [{"role": "user", "content": "Count to 5."}], "stream": True},
            ) as response:
                assert response.status_code == 200
                assert response.headers["content-type"].startswith("text/event-stream")
                body = "".join([chunk async for chunk in response.aiter_text()])
    events = parse_sse(body)  # (a) every chunk is valid SSE
    assert events[-1]["type"] == "done", f"last event was {events[-1]}"  # (b) done arrives at the end
    assert events[-1]["input_tokens"] + events[-1]["output_tokens"] > 0  # (c) positive token count
    return events


# ── Fake OpenAI-compatible client for local tests ──────────────────────────
class _FakeStream:
    def __init__(self, tokens: list[str]) -> None:
        chunks = [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=t))], usage=None) for t in tokens]
        chunks.append(SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=12, completion_tokens=len(tokens))))
        self._chunks = iter(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._chunks)
        except StopIteration:
            raise StopAsyncIteration


class _FakeCompletions:
    async def create(self, **kwargs):
        if kwargs.get("stream"):
            return _FakeStream(["1", ", 2", ", 3", ", 4", ", 5"])
        text = f"Echo: {kwargs['messages'][-1]['content'][:40]}"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=4),
        )


class _FakeEmbeddings:
    async def create(self, model, input):
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=[float(len(t)), 1.0, 0.5]) for i, t in enumerate(input)])


class FakeClient:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions())
        self.embeddings = _FakeEmbeddings()

    async def close(self) -> None:
        pass


@asynccontextmanager
async def fake_lifespan(app: FastAPI):
    app.state.llm = app.state.openai = FakeClient()
    app.state.start_time = time.time()
    yield


def run_checks(test_app: FastAPI, label: str) -> None:
    from fastapi.testclient import TestClient

    headers = {"X-API-Key": "dev-key-123"}
    # chromadb.Client() is process-wide: a unique name keeps fake (3-dim) and real (1536-dim) runs apart
    collection = f"m19_{uuid.uuid4().hex[:6]}"
    with TestClient(test_app) as client:
        print(f"Exercise 1 ({label}): /v1/embed")
        ok = client.post("/v1/embed", headers=headers, json={"texts": ["RAG", "vector search"]})
        print(f"  status={ok.status_code} count={ok.json()['count']} dimensions={ok.json()['dimensions']}")
        too_many = client.post("/v1/embed", headers=headers, json={"texts": ["x"] * 101})
        print(f"  101 texts -> {too_many.status_code} (validation error)")
        assert ok.status_code == 200 and too_many.status_code == 422

        print(f"\nExercise 2 ({label}): ConversationStore + GET /v1/sessions/{{id}}")
        session_id = f"demo-{int(time.time() * 1000)}"
        chat = client.post(
            "/v1/chat", headers=headers,
            json={"messages": [{"role": "user", "content": "What is RAG? One sentence."}], "session_id": session_id},
        )
        print(f"  chat -> {chat.status_code}: {chat.json().get('response', chat.json())!s:.100}")
        client.post("/v1/rag/index", json={"collection_name": collection, "documents": [{"text": "RAG retrieves documents.", "metadata": {"source": "rag.md"}}]})
        rag = client.post("/v1/rag/query", json={"query": "What does RAG do?", "collection_name": collection, "k": 1, "session_id": session_id})
        print(f"  rag  -> {rag.status_code}: {rag.json().get('answer', rag.json())!s:.100}")
        history = client.get(f"/v1/sessions/{session_id}", headers=headers).json()
        for message in history["messages"]:
            print(f"    [{message['source']}/{message['role']}] {message['content'][:70]}")
        assert history["message_count"] == 4

        print(f"\nExercise 3 ({label}): Prometheus /metrics")
        metrics = client.get("/metrics").text
        for name in ("http_requests_total", "http_request_duration_seconds", "llm_tokens_total"):
            line = next((l for l in metrics.splitlines() if l.startswith(name) and not l.startswith("#")), "")
            print(f"  {line or name + ' (missing)'}")
            assert name in metrics

    print(f"\nExercise 4 ({label}): streaming integration test with httpx.AsyncClient")
    events = asyncio.run(check_streaming_endpoint(test_app))
    tokens = "".join(e["content"] for e in events if e["type"] == "token")
    print(f"  {len(events)} SSE events, text={tokens!r}, done={events[-1]}")


def run_local_tests() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        run_checks(build_exercise_app(lifespan=fake_lifespan, db_path=str(Path(directory) / "conv.db")), "fake LLM")
    try:
        parse_sse("data: {}\nnot-sse\n\n")
    except (AssertionError, json.JSONDecodeError):
        print("  malformed SSE correctly rejected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Module 19 exercises")
    parser.add_argument("--run-api-exercises", action="store_true", help="Run against OpenRouter (uses API quota).")
    arguments = parser.parse_args()
    run_local_tests()
    print("\nLocal Module 19 exercise tests passed.")
    if arguments.run_api_exercises:
        print()
        run_checks(build_exercise_app(), "OpenRouter")
    else:
        print("Use --run-api-exercises to run the exercises against the real API.")
