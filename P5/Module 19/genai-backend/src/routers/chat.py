# src/routers/chat.py
import json
import time
from typing import AsyncGenerator, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from fastapi.responses import StreamingResponse

from src.config import NO_REASONING
from src.middleware.auth import verify_api_key
from src.middleware.rate_limit import rate_limit_dep
from src.models.requests import ChatRequest
from src.models.responses import ChatResponse
from src.services.memory import log_to_db

router = APIRouter()

# The book defines Message / ChatRequest / ChatResponse inline here "for clarity";
# they are imported from src.models so the model validator (19.4) also applies to /v1/chat.


def build_messages(request: ChatRequest) -> list[dict]:
    # OpenAI-style APIs take the system prompt as the first message (Anthropic uses system=...).
    api_messages = [{"role": m.role, "content": m.content} for m in request.messages]
    if request.system_prompt:
        api_messages.insert(0, {"role": "system", "content": request.system_prompt})
    return api_messages


# ── Non-streaming endpoint ────────────────────────────────────────────────
@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    req: Request,
    background_tasks: BackgroundTasks,
    api_key: str = Depends(rate_limit_dep),  # rate_limit_dep also runs verify_api_key
) -> ChatResponse:
    start = time.perf_counter()
    client = req.app.state.llm

    response = await client.chat.completions.create(
        model=request.model,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        messages=build_messages(request),
        extra_body=NO_REASONING,
    )
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    answer = response.choices[0].message.content or ""
    input_tokens = response.usage.prompt_tokens
    output_tokens = response.usage.completion_tokens
    req.app.state.tokens_total = getattr(req.app.state, "tokens_total", 0) + input_tokens + output_tokens

    # Logging runs after the response is sent (19.7)
    background_tasks.add_task(
        log_to_db, request.session_id or "anonymous", request.messages[-1].content,
        answer, input_tokens + output_tokens, latency_ms,
    )
    return ChatResponse(
        response=answer,
        session_id=request.session_id,
        model=request.model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
    )


# ── Streaming endpoint (Server-Sent Events) ───────────────────────────────
async def stream_chat_response(
    client,
    messages: list[dict],
    model: str,
    max_tokens: int,
    system_prompt: Optional[str],
) -> AsyncGenerator[str, None]:
    """
    Yield SSE-formatted events.
    Format: "data: {json}\n\n"
    Client reads: EventSource or fetch with ReadableStream
    """
    try:
        if system_prompt:
            messages = [{"role": "system", "content": system_prompt}, *messages]
        # Book: async with client.messages.stream(...) as stream: async for text in stream.text_stream
        stream = await client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=messages,
            stream=True,
            stream_options={"include_usage": True},  # final chunk carries token usage
            extra_body=NO_REASONING,
        )
        usage = None
        async for chunk in stream:
            if getattr(chunk, "usage", None):
                usage = chunk.usage
            if chunk.choices and chunk.choices[0].delta.content:
                event = json.dumps({"type": "token", "content": chunk.choices[0].delta.content})
                yield f"data: {event}\n\n"

        # Send final usage stats
        done_event = json.dumps({
            "type": "done",
            "input_tokens": usage.prompt_tokens if usage else 0,
            "output_tokens": usage.completion_tokens if usage else 0,
        })
        yield f"data: {done_event}\n\n"
    except Exception as e:
        error_event = json.dumps({"type": "error", "detail": str(e)})
        yield f"data: {error_event}\n\n"


@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    req: Request,
    api_key: str = Depends(verify_api_key),
) -> StreamingResponse:
    client = req.app.state.llm
    api_messages = [{"role": m.role, "content": m.content} for m in request.messages]
    return StreamingResponse(
        stream_chat_response(
            client=client,
            messages=api_messages,
            model=request.model,
            max_tokens=request.max_tokens,
            system_prompt=request.system_prompt,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable nginx buffering
            "Transfer-Encoding": "chunked",
        },
    )
