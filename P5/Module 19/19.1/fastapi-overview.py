"""FastAPI is the standard for building production Python APIs."""
import sys

BENEFITS = {
    "Async-first": "LLM API calls are I/O-bound; async lets you serve many concurrent requests without threads",
    "Pydantic validation": "request/response schemas are validated automatically",
    "Server-Sent Events": "first-class streaming support for LLM token streams",
    "Auto-generated docs": "OpenAPI spec at /docs, importable by frontend teams",
}

ARCHITECTURE = """Client (browser / mobile)
    ↓  HTTP POST /chat
FastAPI app (uvicorn)
    ↓  SDK call
LLM API (OpenRouter here; Anthropic / OpenAI in the book)
    ↓  stream
FastAPI SSE response
    ↓  token-by-token
Client"""


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # "↓" is not in the Windows cp1252 console
    for name, description in BENEFITS.items():
        print(f"{name}: {description}")
    print("\nTypical GenAI backend architecture:\n" + ARCHITECTURE)
