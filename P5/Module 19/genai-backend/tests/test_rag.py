# tests/test_rag.py - RAG endpoints with a fake embedding/LLM client (no API calls)
from types import SimpleNamespace

from fastapi.testclient import TestClient

from src.main import app


class FakeEmbeddings:
    async def create(self, model, input):
        vocabulary = ["rag", "chunk", "vector", "llm"]
        data = [
            SimpleNamespace(index=i, embedding=[float(text.lower().count(w)) + 0.01 for w in vocabulary])
            for i, text in enumerate(input)
        ]
        return SimpleNamespace(data=data)


class FakeCompletions:
    async def create(self, **kwargs):
        context = kwargs["messages"][-1]["content"]
        message = SimpleNamespace(content=f"Answer based on {context.count('[Source')} source(s).")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def make_client() -> TestClient:
    client = TestClient(app)
    client.__enter__()  # run the lifespan, then swap in fakes
    fake = SimpleNamespace(embeddings=FakeEmbeddings(), chat=SimpleNamespace(completions=FakeCompletions()))
    app.state.llm = app.state.openai = fake
    return client


def test_query_unknown_collection_returns_404():
    client = make_client()
    response = client.post("/v1/rag/query", json={"query": "what is rag?", "collection_name": "missing"})
    assert response.status_code == 404


def test_index_then_query():
    client = make_client()
    indexed = client.post(
        "/v1/rag/index",
        json={
            "collection_name": "test_docs",
            "documents": [
                {"text": "RAG retrieves documents for the LLM.", "metadata": {"source": "rag.md"}},
                {"text": "Chunk size and chunk overlap matter.", "metadata": {"source": "chunk.md"}},
            ],
        },
    )
    assert indexed.status_code == 200 and indexed.json()["indexed"] == 2

    response = client.post("/v1/rag/query", json={"query": "How does RAG help an LLM?", "collection_name": "test_docs", "k": 1})
    body = response.json()
    assert response.status_code == 200
    assert body["chunks_used"] == 1 and body["sources"][0]["source"] == "rag.md"


def test_index_requires_documents():
    client = make_client()
    assert client.post("/v1/rag/index", json={"collection_name": "x", "documents": []}).status_code == 400
