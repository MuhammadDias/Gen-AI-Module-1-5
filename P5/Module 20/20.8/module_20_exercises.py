"""Module 20 exercises - observability for the genai-backend app from Module 19.

python module_20_exercises.py                       -> local tests (fake LLM + offline keyword judge)
python module_20_exercises.py --run-api-exercises   -> same exercises against OpenRouter (LLM judge)
uvicorn module_20_exercises:app --port 8000          -> serve the observable app
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import random
import re
import sqlite3
import sys
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

sys.stdout.reconfigure(encoding="utf-8")

BACKEND_DIR = Path(__file__).resolve().parents[2] / "Module 19" / "genai-backend"
sys.path.insert(0, str(BACKEND_DIR))


def load_section(relative_path: str):
    """Load an earlier section file (folder/file names contain spaces and hyphens)."""
    path = Path(__file__).resolve().parents[2] / relative_path
    name = "p5_" + "".join(ch if ch.isalnum() else "_" for ch in relative_path)
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


logging_mod = load_section("Module 20/20.2/structured-logging.py")
tracing_mod = load_section("Module 20/20.3/request-tracing.py")
judge_mod = load_section("Module 20/20.4/llm-as-judge.py")
EvalScore, RAGEvalCase = judge_mod.EvalScore, judge_mod.RAGEvalCase

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query, Request  # noqa: E402

from src import main as backend_main  # noqa: E402
from src.config import EMBEDDING_MODEL, NO_REASONING  # noqa: E402
from src.middleware.auth import verify_api_key  # noqa: E402
from src.models.requests import ChatRequest, RAGRequest  # noqa: E402
from src.routers import chat as chat_router  # noqa: E402
from src.routers import rag as rag_router  # noqa: E402

DB_LOCK = threading.Lock()


def connect(db_path: str) -> sqlite3.Connection:
    return sqlite3.connect(db_path, check_same_thread=False)


# ════════════════════════════════════════════════════════════════════════════
# Exercise 4: cost attribution
# ════════════════════════════════════════════════════════════════════════════
# USD per 1M tokens (input, output). OpenRouter ":free" models really cost $0; they are
# billed here at a reference rate so the analytics show non-zero numbers.
PRICING_PER_1M = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "openai/text-embedding-3-small": (0.02, 0.0),
}
REFERENCE_PRICE = (0.15, 0.60)


def price_call(model: str, input_tokens: int, output_tokens: int) -> float:
    input_rate, output_rate = PRICING_PER_1M.get(model, REFERENCE_PRICE)
    return (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000


class CostTracker:
    def __init__(self, db_path: str) -> None:
        self._conn = connect(db_path)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS llm_calls (
                   id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, session_id TEXT, model TEXT,
                   operation TEXT, input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL)"""
        )
        self._conn.commit()

    def record(self, session_id: str | None, model: str, input_tokens: int, output_tokens: int,
               operation: str = "chat", ts: float | None = None) -> float:
        cost = price_call(model, input_tokens, output_tokens)
        with DB_LOCK:
            self._conn.execute(
                "INSERT INTO llm_calls (ts, session_id, model, operation, input_tokens, output_tokens, cost_usd) "
                "VALUES (?,?,?,?,?,?,?)",
                (ts or time.time(), session_id or "anonymous", model, operation, input_tokens, output_tokens, cost),
            )
            self._conn.commit()
        return round(cost, 8)

    def session_cost(self, session_id: str) -> dict:
        with DB_LOCK:
            calls, tin, tout, cost = self._conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0), "
                "COALESCE(SUM(cost_usd),0) FROM llm_calls WHERE session_id=?",
                (session_id,),
            ).fetchone()
        return {"session_id": session_id, "calls": calls, "input_tokens": tin,
                "output_tokens": tout, "total_cost_usd": round(cost, 8)}

    def daily(self, days: int = 30) -> list[dict]:
        since = time.time() - days * 86400
        with DB_LOCK:
            rows = self._conn.execute(
                "SELECT date(ts, 'unixepoch') AS day, COUNT(*), SUM(input_tokens), SUM(output_tokens), SUM(cost_usd) "
                "FROM llm_calls WHERE ts >= ? GROUP BY day ORDER BY day",
                (since,),
            ).fetchall()
        return [{"date": d, "calls": c, "input_tokens": i, "output_tokens": o, "cost_usd": round(cost, 8)}
                for d, c, i, o, cost in rows]


# ════════════════════════════════════════════════════════════════════════════
# Exercise 3: HallucinationMonitor
# ════════════════════════════════════════════════════════════════════════════
class HallucinationMonitor:
    def __init__(self, db_path: str, sample_rate: float = 0.10,
                 judge_fn: Callable[[str, str], EvalScore] | None = None, seed: int | None = None) -> None:
        self.sample_rate = sample_rate
        self.judge_fn = judge_fn or judge_mod.eval_hallucination
        self._rng = random.Random(seed)
        self._conn = connect(db_path)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS hallucination_checks (
                   id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, question TEXT, answer TEXT,
                   score REAL, hallucinated INTEGER, reasoning TEXT)"""
        )
        self._conn.commit()

    def should_sample(self) -> bool:  # (a) sample 10% of responses
        return self._rng.random() < self.sample_rate

    def check(self, question: str, answer: str, context: str, ts: float | None = None) -> EvalScore:
        result = self.judge_fn(answer, context)  # (b) run eval_hallucination
        with DB_LOCK:  # (c) store in SQLite
            self._conn.execute(
                "INSERT INTO hallucination_checks (ts, question, answer, score, hallucinated, reasoning) "
                "VALUES (?,?,?,?,?,?)",
                (ts or time.time(), question, answer, result.score, int(not result.passed), result.reasoning),
            )
            self._conn.commit()
        return result

    def maybe_schedule(self, background_tasks: BackgroundTasks, question: str, answer: str, context: str) -> bool:
        if not self.should_sample():
            return False
        background_tasks.add_task(self.check, question, answer, context)  # judged after the response is sent
        return True

    def rolling_rate(self, days: int = 7) -> dict:  # (d) 7-day rolling rate
        since = time.time() - days * 86400
        with DB_LOCK:
            samples, hallucinated, avg_score = self._conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(hallucinated),0), AVG(score) FROM hallucination_checks WHERE ts >= ?",
                (since,),
            ).fetchone()
        return {
            "window_days": days,
            "samples": samples,
            "hallucinations": hallucinated,
            "hallucination_rate": round(hallucinated / samples, 4) if samples else 0.0,
            "avg_score": round(avg_score, 4) if avg_score is not None else None,
        }


# ════════════════════════════════════════════════════════════════════════════
# Exercise 1: traced RAG endpoint (embed / retrieve / rerank / generate spans)
# ════════════════════════════════════════════════════════════════════════════
def tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2}


def lexical_rerank(query: str, candidates: list[dict], k: int) -> list[dict]:
    """Blend vector similarity with query-term overlap and keep the best k."""
    q = tokens(query)
    for c in candidates:
        overlap = len(q & tokens(c["text"])) / max(len(q), 1)
        c["rerank_score"] = round(0.7 * c["score"] + 0.3 * overlap, 4)
    return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)[:k]


def build_exercise_app(lifespan=None, db_path: str | None = None,
                       judge_fn: Callable[[str, str], EvalScore] | None = None,
                       sample_rate: float = 0.10, seed: int | None = None) -> FastAPI:
    db_path = db_path or str(Path(tempfile.gettempdir()) / "m20_observability.db")
    app = FastAPI(title="GenAI Backend - Module 20 exercises", lifespan=lifespan or backend_main.lifespan)
    app.state.tracer = tracing_mod.Tracer()
    app.state.costs = CostTracker(db_path)
    app.state.monitor = HallucinationMonitor(db_path, sample_rate=sample_rate, judge_fn=judge_fn, seed=seed)
    app.middleware("http")(logging_mod.log_requests)  # 20.2 structured request logs

    @app.post("/v1/rag/query")
    async def traced_rag_query(request: RAGRequest, req: Request, background_tasks: BackgroundTasks) -> dict:
        tracer, oai, llm = req.app.state.tracer, req.app.state.openai, req.app.state.llm
        collection = getattr(req.app.state, "chroma_collections", {}).get(request.collection_name)
        if collection is None:
            raise HTTPException(status_code=404, detail=f"Collection '{request.collection_name}' not found.")
        tid = str(uuid.uuid4())[:8]
        with tracer.span("rag_request", trace_id=tid, question=request.query[:80]) as root:
            with tracer.span("embedding", trace_id=tid, parent_id=root.span_id, model=EMBEDDING_MODEL) as span:
                emb = await oai.embeddings.create(model=EMBEDDING_MODEL, input=[request.query])
                q_vector = emb.data[0].embedding
                span.set("dimensions", len(q_vector))
                app.state.costs.record(request.session_id, EMBEDDING_MODEL,
                                       getattr(getattr(emb, "usage", None), "prompt_tokens", 0) or 0, 0, "embedding")
            with tracer.span("retrieval", trace_id=tid, parent_id=root.span_id) as span:
                n = min(request.k * 2, collection.count())  # over-fetch so the reranker has candidates
                res = collection.query(query_embeddings=[q_vector], n_results=n,
                                       include=["documents", "distances", "metadatas"])
                candidates = [
                    {"text": doc, "score": round(1 - dist / 2, 4), **(meta or {})}
                    for doc, dist, meta in zip(res["documents"][0], res["distances"][0], res["metadatas"][0])
                ]
                span.set("chunks_returned", len(candidates))
                span.set("top_score", candidates[0]["score"] if candidates else 0)
            with tracer.span("reranking", trace_id=tid, parent_id=root.span_id) as span:
                chunks = lexical_rerank(request.query, candidates, request.k)
                span.set("kept", len(chunks))
                span.set("top_rerank_score", chunks[0]["rerank_score"] if chunks else 0)
            with tracer.span("generation", trace_id=tid, parent_id=root.span_id, model=request.model) as span:
                context = "\n\n---\n\n".join(f"[Source: {c.get('source', 'unknown')}]\n{c['text']}" for c in chunks)
                response = await llm.chat.completions.create(
                    model=request.model, max_tokens=512, extra_body=NO_REASONING,
                    messages=[
                        {"role": "system", "content": "Answer the question using ONLY the provided context. "
                                                      "If the context is insufficient, say so clearly."},
                        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {request.query}"},
                    ],
                )
                answer = response.choices[0].message.content or ""
                usage = response.usage
                span.set("input_tokens", usage.prompt_tokens)
                span.set("output_tokens", usage.completion_tokens)
                span.set("cost_usd", app.state.costs.record(request.session_id, request.model,
                                                            usage.prompt_tokens, usage.completion_tokens, "rag"))
            root.set("total_chunks", len(chunks))
        sampled = app.state.monitor.maybe_schedule(background_tasks, request.query, answer, context)
        return {
            "answer": answer,
            "sources": [{k: v for k, v in c.items() if k != "text"} | {"text": c["text"][:100]} for c in chunks],
            "trace_id": tid,
            "hallucination_sampled": sampled,
            "spans": [s.to_dict() for s in tracer.get_trace(tid)],
        }

    # Exercise 4: every chat call is attributed to its session
    @app.post("/v1/chat")
    async def chat(request: ChatRequest, req: Request, background_tasks: BackgroundTasks,
                   api_key: str = Depends(verify_api_key)):
        result = await chat_router.chat(request, req, background_tasks, api_key)
        app.state.costs.record(request.session_id, request.model, result.input_tokens, result.output_tokens, "chat")
        return result

    @app.get("/analytics/cost")
    async def session_cost(session_id: str = Query(..., min_length=1), api_key: str = Depends(verify_api_key)) -> dict:
        return app.state.costs.session_cost(session_id)

    @app.get("/analytics/cost/daily")
    async def daily_cost(api_key: str = Depends(verify_api_key)) -> dict:
        days = app.state.costs.daily(30)
        return {"days": days, "total_cost_usd": round(sum(d["cost_usd"] for d in days), 8)}

    # Exercise 3
    @app.get("/monitoring/hallucination-rate")
    async def hallucination_rate() -> dict:
        return app.state.monitor.rolling_rate(7)

    app.include_router(rag_router.router, prefix="/v1", tags=["rag"])  # /v1/rag/index from Module 19
    return app


app = build_exercise_app()


# ════════════════════════════════════════════════════════════════════════════
# Exercise 2: nightly evaluation job
# ════════════════════════════════════════════════════════════════════════════
FACTS = [
    ("What is RAG?", "RAG retrieves relevant documents at inference time and adds them to the prompt."),
    ("What does ChromaDB store?", "ChromaDB stores embeddings, documents and metadata for similarity search."),
    ("Why chunk documents?", "Chunking splits long documents so each piece fits the embedding model and stays focused."),
    ("What is HyDE?", "HyDE embeds a hypothetical answer instead of the raw question to improve retrieval."),
    ("What does BM25 measure?", "BM25 scores keyword relevance using term frequency and inverse document frequency."),
    ("What is reciprocal rank fusion?", "Reciprocal rank fusion merges ranked lists by summing one over rank plus sixty."),
    ("Why use streaming responses?", "Streaming sends tokens as they are generated so users see output sooner."),
    ("What does a trace contain?", "A trace contains spans that share a trace id and record timing for each step."),
    ("What is LLM-as-judge?", "LLM-as-judge uses a strong model to score answers for faithfulness and relevance."),
    ("Why rate limit an API?", "Rate limiting protects the API and the LLM budget from bursts of requests."),
]
HALLUCINATIONS = [
    "It was invented by NASA in 1969 and requires a quantum computer.",
    "This feature is only available on the enterprise plan for 500 dollars per month.",
]


def seed_conversation_pairs(db_path: str, n: int = 50, seed: int = 7, hallucination_rate: float = 0.2) -> None:
    rng = random.Random(seed)
    with connect(db_path) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS conversation_pairs (
                   id INTEGER PRIMARY KEY AUTOINCREMENT, question TEXT, context TEXT,
                   answer TEXT, ground_truth TEXT, created_at REAL)"""
        )
        conn.execute("DELETE FROM conversation_pairs")
        for i in range(n):
            question, fact = FACTS[i % len(FACTS)]
            answer = fact if rng.random() >= hallucination_rate else f"{fact} {rng.choice(HALLUCINATIONS)}"
            conn.execute(
                "INSERT INTO conversation_pairs (question, context, answer, ground_truth, created_at) VALUES (?,?,?,?,?)",
                (question, fact, answer, fact, time.time() - i * 600),
            )


def load_conversation_pairs(db_path: str, limit: int = 50) -> list[RAGEvalCase]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT question, context, answer, ground_truth FROM conversation_pairs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [RAGEvalCase(question=q, context=c, answer=a, ground_truth=g) for q, c, a, g in rows]


def send_slack_alert(text: str, webhook_url: str | None = None) -> bool:
    webhook_url = webhook_url or os.getenv("SLACK_WEBHOOK_URL")
    if not webhook_url:
        print(f"  [slack] SLACK_WEBHOOK_URL not set - would send:\n{text}")
        return False
    import httpx

    httpx.post(webhook_url, json={"text": text}, timeout=10).raise_for_status()
    return True


def run_nightly_eval(db_path: str, output_dir: str, limit: int = 50, threshold: float = 0.75,
                     eval_suite_fn: Callable[[list[RAGEvalCase]], dict] | None = None,
                     notifier: Callable[[str], object] = send_slack_alert, today: date | None = None) -> dict:
    cases = load_conversation_pairs(db_path, limit)
    results = (eval_suite_fn or judge_mod.run_eval_suite)(cases)
    day = (today or datetime.now(timezone.utc).date()).isoformat()
    out_path = Path(output_dir) / f"eval_{day}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"date": day, "judge_model": judge_mod.JUDGE_MODEL, **results}, indent=2))
    low = {m: s for m, s in results["summary"].items() if m != "n" and s < threshold}
    if low:
        lines = [f"• {m}: {s:.3f} (< {threshold})" for m, s in low.items()]
        notifier(f":warning: Nightly RAG eval {day} - {len(low)} metric(s) below threshold\n" + "\n".join(lines))
    return {"path": str(out_path), "summary": results["summary"], "alerted": bool(low), "low_metrics": low}


# ── Offline judge + fake LLM client for local tests ─────────────────────────
def keyword_hallucination(answer: str, context: str) -> EvalScore:
    """Offline stand-in for eval_hallucination: squared share of answer words found in the context."""
    words = tokens(answer)
    supported = len(words & tokens(context)) / max(len(words), 1)
    score = round(supported ** 2, 3)  # squared so a few unsupported claims are penalised hard
    return EvalScore(score=score, reasoning=f"{supported:.0%} of answer terms appear in the context", passed=score >= 0.7)


def keyword_relevance(question: str, answer: str) -> EvalScore:
    q = {w[:4] for w in tokens(question) - {"what", "why", "does", "the", "use"}}  # crude stemming
    coverage = len(q & {w[:4] for w in tokens(answer)}) / max(len(q), 1)
    score = round(min(1.0, 0.4 + coverage), 3) if coverage else 0.0
    return EvalScore(score=score, reasoning="question-term coverage", passed=score >= 0.7)


@contextmanager
def offline_judge():
    names = ("eval_faithfulness", "eval_answer_relevance", "eval_hallucination")
    originals = {n: getattr(judge_mod, n) for n in names}
    judge_mod.eval_faithfulness = keyword_hallucination
    judge_mod.eval_hallucination = keyword_hallucination
    judge_mod.eval_answer_relevance = keyword_relevance
    try:
        yield
    finally:
        for n, fn in originals.items():
            setattr(judge_mod, n, fn)


def fake_embedding(text: str) -> list[float]:
    lowered = text.lower()
    return [lowered.count(w) + 0.01 for w in ("rag", "vector", "trace", "cost", "stream")]


class _FakeCompletions:
    async def create(self, **kwargs):
        user = kwargs["messages"][-1]["content"]
        context = user.split("Context:\n", 1)[-1].split("\n\nQuestion:")[0]
        first = next((line for line in context.splitlines() if line and not line.startswith(("[Source", "---"))), "")
        text = first or f"Echo: {user[:40]}"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                               usage=SimpleNamespace(prompt_tokens=len(user.split()), completion_tokens=len(text.split())))


class _FakeEmbeddings:
    async def create(self, model, input):
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=fake_embedding(t)) for i, t in enumerate(input)],
                               usage=SimpleNamespace(prompt_tokens=sum(len(t.split()) for t in input)))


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


DOCS = [
    {"text": "RAG combines a vector search step with generation so answers cite retrieved text.", "metadata": {"source": "rag.md"}},
    {"text": "A trace groups spans for embedding, retrieval, reranking and generation of one request.", "metadata": {"source": "trace.md"}},
    {"text": "Cost attribution records model, input tokens and output tokens per session.", "metadata": {"source": "cost.md"}},
    {"text": "Streaming responses send tokens over SSE as soon as they are generated.", "metadata": {"source": "stream.md"}},
]


def run_app_checks(test_app: FastAPI, label: str, extra_requests: int = 0) -> None:
    from fastapi.testclient import TestClient

    headers = {"X-API-Key": "dev-key-123"}
    # chromadb.Client() is process-wide: a unique name keeps fake (3-dim) and real (1536-dim) runs apart
    collection = f"m20_{uuid.uuid4().hex[:6]}"
    session = f"sess-{uuid.uuid4().hex[:6]}"
    with TestClient(test_app) as client:
        print(f"Exercise 1 ({label}): traced RAG endpoint - spans are logged as JSON lines above each summary")
        client.post("/v1/rag/index", json={"collection_name": collection, "documents": DOCS})
        body = client.post("/v1/rag/query", json={"query": "What does a trace contain for a RAG request?",
                                                   "collection_name": collection, "k": 2, "session_id": session}).json()
        print(f"  answer: {body['answer'][:110]}")
        for span in body["spans"]:
            print(f"  span {span['name']:<12} {span['duration_ms']:>8} ms  {span['attributes']}")
        names = {s["name"] for s in body["spans"]}
        assert {"embedding", "retrieval", "reranking", "generation", "rag_request"} <= names

        print(f"\nExercise 4 ({label}): cost attribution")
        client.post("/v1/chat", headers=headers, json={"messages": [{"role": "user", "content": "Say hi in 3 words."}],
                                                      "session_id": session, "max_tokens": 50})
        cost = client.get("/analytics/cost", params={"session_id": session}, headers=headers).json()
        print(f"  session {session}: {cost}")
        assert cost["calls"] >= 3  # embedding + rag generation + chat
        daily = client.get("/analytics/cost/daily", headers=headers).json()
        for day in daily["days"][-5:]:
            print(f"  {day['date']}: {day['calls']} calls, ${day['cost_usd']:.6f}")
        print(f"  30-day total: ${daily['total_cost_usd']:.6f}")

        print(f"\nExercise 3 ({label}): HallucinationMonitor (sample rate {test_app.state.monitor.sample_rate:.0%})")
        questions = ["What does RAG combine?", "How are tokens streamed?", "What is recorded per session for cost?"]
        sampled = 0
        root_logger = logging.getLogger()
        previous_level = root_logger.level
        root_logger.setLevel(logging.WARNING)  # do not print JSON logs for every extra request
        for i in range(extra_requests):
            response = client.post("/v1/rag/query", json={"query": questions[i % 3], "collection_name": collection, "k": 1})
            sampled += response.json()["hallucination_sampled"]
        root_logger.setLevel(previous_level)
        rate = client.get("/monitoring/hallucination-rate").json()
        print(f"  {extra_requests + 1} RAG responses -> {sampled + int(body['hallucination_sampled'])} sampled; 7-day: {rate}")


def run_local_tests() -> None:
    logging_mod.configure_logging("INFO")
    for noisy in ("httpx", "httpx2", "chromadb"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db = str(Path(tmp) / "obs.db")
        test_app = build_exercise_app(lifespan=fake_lifespan, db_path=db,
                                      judge_fn=keyword_hallucination, sample_rate=0.10, seed=3)
        # Older cost rows so the daily endpoint shows several days
        for days_ago, tin, tout in ((40, 900, 300), (2, 1200, 400), (1, 800, 200)):
            test_app.state.costs.record("history", "gpt-4o-mini", tin, tout, ts=time.time() - days_ago * 86400)
        # Monitor rows outside the 7-day window must be ignored
        test_app.state.monitor.check("old", "NASA invented it in 1969.", "RAG retrieves text.", ts=time.time() - 9 * 86400)
        run_app_checks(test_app, "fake LLM", extra_requests=29)
        rate = test_app.state.monitor.rolling_rate(7)
        assert rate["samples"] >= 1 and test_app.state.monitor.rolling_rate(30)["samples"] == rate["samples"] + 1

        # Monitor sampling statistics: ~10% of 1000 responses
        monitor = HallucinationMonitor(str(Path(tmp) / "sample.db"), judge_fn=keyword_hallucination, seed=1)
        hits = sum(monitor.should_sample() for _ in range(1000))
        print(f"  sampling check: {hits}/1000 responses sampled ({hits / 10:.1f}%)")
        assert 70 <= hits <= 130

        print("\nExercise 2 (offline keyword judge): nightly evaluation job")
        pairs_db = str(Path(tmp) / "conversations.db")
        seed_conversation_pairs(pairs_db, n=50, hallucination_rate=0.5)  # a bad night: half the answers drift
        alerts: list[str] = []
        with offline_judge():
            report = run_nightly_eval(pairs_db, str(Path(tmp) / "eval_results"), limit=50,
                                      notifier=alerts.append, today=date(2026, 12, 10))
        print(f"  saved {Path(report['path']).name}: {report['summary']}")
        print(f"  alerted={report['alerted']} low={report['low_metrics']}")
        for alert in alerts:
            print("  slack message:", alert.replace("\n", " | "))
        saved = json.loads(Path(report["path"]).read_text())
        assert saved["summary"]["n"] == 50 and len(saved["results"]) == 50

        # A clean dataset must not alert
        with connect(pairs_db) as conn:
            conn.execute("UPDATE conversation_pairs SET answer = context")
        with offline_judge():
            clean = run_nightly_eval(pairs_db, str(Path(tmp) / "eval_results"), notifier=alerts.append,
                                     today=date(2026, 12, 11))
        print(f"  clean dataset -> alerted={clean['alerted']} summary={clean['summary']}")
        assert not clean["alerted"] and len(alerts) == 1


def run_api_exercises(nightly_limit: int) -> None:
    print("\n=== API exercises (OpenRouter) ===")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        # sample_rate=1.0 so the live run actually exercises the LLM judge on every RAG answer
        live_app = build_exercise_app(db_path=str(Path(tmp) / "live.db"), sample_rate=1.0)
        run_app_checks(live_app, "OpenRouter", extra_requests=1)

        print(f"\nExercise 2 (LLM judge, {nightly_limit} pairs - each pair costs 3 judge calls)")
        pairs_db = str(Path(tmp) / "conversations.db")
        seed_conversation_pairs(pairs_db, n=50)
        output_dir = Path(__file__).resolve().parent / "eval_results"
        report = run_nightly_eval(pairs_db, str(output_dir), limit=nightly_limit)
        print(f"  saved {report['path']}: {report['summary']} alerted={report['alerted']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Module 20 exercises")
    parser.add_argument("--run-api-exercises", action="store_true", help="Run against OpenRouter (uses API quota).")
    parser.add_argument("--nightly-limit", type=int, default=3,
                        help="Conversation pairs for the live nightly eval (book: 50; free tier allows ~50 calls/day).")
    arguments = parser.parse_args()
    run_local_tests()
    print("\nLocal Module 20 exercise tests passed.")
    if arguments.run_api_exercises:
        run_api_exercises(arguments.nightly_limit)
    else:
        print("Use --run-api-exercises to run the exercises against the real API.")
