# src/main.py
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src import config

log = logging.getLogger("ai_backend")


# ── Lifespan: startup and shutdown ────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: initialise shared resources
    from src.services.llm import create_async_client

    # Book creates AsyncAnthropic (chat) + AsyncOpenAI (embeddings); both go through OpenRouter here.
    app.state.llm = create_async_client()
    app.state.openai = create_async_client()
    app.state.start_time = time.time()
    log.info("Application started")
    yield
    # Shutdown: close connections, flush buffers
    await app.state.llm.close()
    await app.state.openai.close()
    log.info("Application shut down cleanly")


# ── App ───────────────────────────────────────────────────────────────────
app = FastAPI(
    title="GenAI Backend API",
    version="1.0.0",
    description="Production API for LLM-powered features",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ──────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)


# ── Request timing middleware ─────────────────────────────────────────────
@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Process-Time-Ms"] = str(elapsed)
    # Counters read by the /metrics endpoint (19.8)
    request.app.state.requests_total = getattr(request.app.state, "requests_total", 0) + 1
    if response.status_code >= 500:
        request.app.state.requests_errored = getattr(request.app.state, "requests_errored", 0) + 1
    return response


# ── Global exception handler ──────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    log.error("Unhandled exception", exc_info=exc, extra={"path": request.url.path})
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )


# ── Include routers ───────────────────────────────────────────────────────
from src.routers import chat, health, rag  # noqa: E402

app.include_router(chat.router, prefix="/v1", tags=["chat"])
app.include_router(rag.router, prefix="/v1", tags=["rag"])
app.include_router(health.router, tags=["ops"])
