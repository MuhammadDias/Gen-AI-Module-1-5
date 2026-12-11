# backend/main.py
import json, time, os, asyncio
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, AsyncGenerator
from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv()

from backend.agent import make_agent, extract_final_answer, extract_tool_calls
from backend.models import QueryRequest, QueryResponse  # book defines both classes inline here
from backend import memory


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent, app.state.checkpointer = make_agent()
    app.state.start_time = time.time()
    yield


app = FastAPI(title="Autonomous Agent API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.post("/agent/query", response_model=QueryResponse)
async def agent_query(req: QueryRequest, background_tasks: BackgroundTasks):
    """Run the agent and return the complete response."""
    start  = time.perf_counter()
    agent  = app.state.agent
    config = {"configurable": {"thread_id": req.session_id}}
    initial_state = {
        "messages":   [{"role": "user", "content": req.query}],
        "iteration":  0,
        "session_id": req.session_id,
    }
    # Book: agent.invoke(...) directly - run in a thread so the sync LLM calls don't block the event loop
    result = await asyncio.to_thread(agent.invoke, initial_state, config=config)
    response = QueryResponse(
        answer     = extract_final_answer(result["messages"]),
        tool_calls = extract_tool_calls(result["messages"]),
        iterations = result["iteration"],
        session_id = req.session_id,
        latency_ms = round((time.perf_counter() - start) * 1000, 2),
    )
    background_tasks.add_task(
        memory.log_interaction, req.session_id, req.query, response.answer,
        response.tool_calls, response.iterations, response.latency_ms,
    )
    return response


async def run_agent_stream(query: str, session_id: str) -> AsyncGenerator[str, None]:
    """Run the agent and stream progress events as SSE."""
    agent  = app.state.agent
    config = {"configurable": {"thread_id": session_id}}
    start  = time.perf_counter()
    # Stream each step event
    initial_state = {
        "messages":   [{"role": "user", "content": query}],
        "iteration":  0,
        "session_id": session_id,
    }
    try:
        # Use astream for async streaming of graph events
        async for event in agent.astream(initial_state, config=config, stream_mode="updates"):
            for node_name, node_output in event.items():
                if node_name == "llm":
                    # Check for tool calls in progress
                    messages = node_output.get("messages", [])
                    for msg in messages:
                        content = msg.get("content", [])
                        if isinstance(content, list):
                            for block in content:
                                if isinstance(block, dict) and block.get("type") == "tool_use":
                                    yield f"data: {json.dumps({'type': 'tool_call', 'tool': block['name'], 'input': block['input']})}\n\n"
                                elif isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
                                    yield f"data: {json.dumps({'type': 'thinking', 'text': block['text'][:200]})}\n\n"
                elif node_name == "tools":
                    messages = node_output.get("messages", [])
                    for msg in messages:
                        for result_block in (msg.get("content") or []):
                            if isinstance(result_block, dict) and result_block.get("type") == "tool_result":
                                yield f"data: {json.dumps({'type': 'tool_result', 'content': str(result_block.get('content', ''))[:300]})}\n\n"
    except Exception as e:  # e.g. OpenRouter 429 - report it instead of cutting the stream
        yield f"data: {json.dumps({'type': 'done', 'answer': f'Agent error: {type(e).__name__}: {e}'})}\n\n"
        return

    # Final answer
    final_state = agent.get_state(config)
    messages    = final_state.values.get("messages", [])
    answer      = extract_final_answer(messages)
    memory.log_interaction(session_id, query, answer, extract_tool_calls(messages),
                           final_state.values.get("iteration", 0), round((time.perf_counter() - start) * 1000, 2))
    yield f"data: {json.dumps({'type': 'done', 'answer': answer})}\n\n"


@app.post("/agent/query/stream")
async def agent_stream(req: QueryRequest) -> StreamingResponse:
    """Stream agent progress events as Server-Sent Events."""
    return StreamingResponse(
        run_agent_stream(req.query, req.session_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/agent/sessions/{session_id}/notes")
async def get_session_notes(session_id: str) -> dict:
    """Return notes saved by the agent in this session."""
    from backend.tools import get_notes
    return {"session_id": session_id, "notes": get_notes(session_id)}


@app.get("/agent/sessions/{session_id}/history")
async def get_session_history(session_id: str) -> dict:
    """Return logged interactions for this session (from SQLite via memory.py)."""
    return {"session_id": session_id, "history": memory.get_history(session_id)}


@app.get("/health")
async def health():
    return {"status": "ok", "uptime_s": round(time.time() - app.state.start_time, 1)}
