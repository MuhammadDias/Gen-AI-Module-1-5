# tests/test_chat.py
from fastapi.testclient import TestClient

from src.main import app

# The book creates TestClient(app) without a "with" block, which skips the lifespan
# (app.state.start_time / app.state.llm are never set). Entering the client runs startup.
client = TestClient(app)
client.__enter__()


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] in ("ok", "degraded")


def test_chat_missing_auth():
    response = client.post("/v1/chat", json={"messages": [{"role": "user", "content": "hi"}]})
    # missing X-API-Key header (the book expects 403; FastAPI >= 0.115 returns 401 for APIKeyHeader)
    assert response.status_code in (401, 403)


def test_chat_invalid_model():
    response = client.post(
        "/v1/chat",
        headers={"X-API-Key": "dev-key-123"},
        json={"messages": [{"role": "user", "content": "hi"}], "model": "gpt-9000"},
    )
    assert response.status_code == 422  # pydantic validation error

# Run: pytest tests/ -v
