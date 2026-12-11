# src/generator.py
import os
from typing import Generator
from openai import OpenAI  # book: import anthropic
from src.retriever import RetrievedChunk
from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning:free")  # book: "claude-sonnet-4-5"

SYSTEM_PROMPT = """You are a research assistant. Answer the user's question using ONLY
the provided source excerpts. Every factual claim must be followed by a citation in the
format [Source N] corresponding to the numbered sources below.

Rules:
- Only use information from the provided sources.
- If the sources don't contain the answer, say: "I don't have enough information to answer that from the provided documents."
- Never fabricate citations or facts.
- Be thorough but concise."""


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks as numbered sources for the prompt."""
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        header = f"[Source {i}] {chunk.source}"
        if chunk.page:
            header += f", page {chunk.page}"
        parts.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(parts)


def stream_answer(
    question:      str,
    chunks:        list[RetrievedChunk],
    history:       list[dict],
    model:         str   = DEFAULT_MODEL,
    max_tokens:    int   = 1536,
    temperature:   float = 0.3,
) -> Generator[str, None, None]:
    """
    Stream the LLM answer token by token.
    Yields text strings. Caller accumulates them.
    """
    # Book: anthropic.Anthropic(...).messages.stream(system=SYSTEM_PROMPT, ...) -> OpenRouter chat stream
    client  = OpenAI(api_key=os.environ["OPEN_ROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")
    context = build_context(chunks)
    user_content = f"""Sources:
{context}

---

Question: {question}"""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + list(history) + [{"role": "user", "content": user_content}]
    stream = client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,  # the book accepts temperature but never sends it
        messages=messages,
        stream=True,
        extra_body={"reasoning": {"enabled": False}},  # reasoning models stream nothing otherwise
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
