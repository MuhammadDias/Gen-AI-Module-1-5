# src/services/llm.py - LLM client wrappers
from openai import AsyncOpenAI

from src import config


def create_async_client() -> AsyncOpenAI:
    """One OpenAI-compatible async client for OpenRouter (chat + embeddings)."""
    return AsyncOpenAI(api_key=config.OPEN_ROUTER_API_KEY or "missing-key", base_url=config.OPENROUTER_BASE_URL)


async def embed_texts(client: AsyncOpenAI, texts: list[str], model: str = config.EMBEDDING_MODEL) -> list[list[float]]:
    response = await client.embeddings.create(model=model, input=texts)
    return [e.embedding for e in sorted(response.data, key=lambda x: x.index)]
