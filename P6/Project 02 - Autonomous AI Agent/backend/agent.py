# backend/agent.py
import json, os
from typing import TypedDict, Annotated, AsyncGenerator
import operator
from openai import OpenAI  # book: import anthropic
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
from backend.tools import TOOL_SCHEMAS, TOOL_FUNCTIONS
from backend.models import DEFAULT_MODEL
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """You are an autonomous AI agent with access to tools: calculator, python_repl, web_search, get_datetime, and save_note.

Use tools whenever they will improve accuracy:
- calculator: for any math
- python_repl: for complex data processing or code generation
- web_search: for current events or facts you are uncertain about
- get_datetime: when the current time is needed
- save_note: to record important findings mid-task

Think step by step. Always verify numerical results with the calculator. When done, give a clear, complete final answer."""

MAX_ITERATIONS = 15


class AgentState(TypedDict):
    messages:    Annotated[list, operator.add]
    iteration:   int
    session_id:  str


def to_openai_messages(messages: list[dict]) -> list[dict]:
    """
    The graph keeps the book's Anthropic-style blocks (text / tool_use / tool_result) so the
    extract_* helpers and the SSE stream stay unchanged; convert them for the chat.completions API.
    """
    out: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            out.append({"role": m["role"], "content": content})
        elif m["role"] == "assistant":
            text = "\n".join(b["text"] for b in content if b.get("type") == "text")
            calls = [
                {"id": b["id"], "type": "function",
                 "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
                for b in content if b.get("type") == "tool_use"
            ]
            msg = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:  # user turn carrying tool results
            for b in content:
                if b.get("type") == "tool_result":
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": b["content"]})
    return out


def make_agent(model: str = DEFAULT_MODEL, client=None) -> tuple:
    """Build and compile the LangGraph ReAct agent. Returns (app, checkpointer)."""
    # Book: anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"]) - OpenRouter here.
    # `client` can be injected (e.g. a fake client in tests).
    client = client or OpenAI(api_key=os.environ["OPEN_ROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")

    # ── Nodes ─────────────────────────────────────────────────────────────
    def llm_node(state: AgentState) -> dict:
        """Call the LLM with tool definitions."""
        response = client.chat.completions.create(
            model=model,
            max_tokens=2048,
            tools=TOOL_SCHEMAS,
            messages=to_openai_messages(state["messages"]),
            extra_body={"reasoning": {"enabled": False}},
        )
        message = response.choices[0].message
        # Convert to a unified message format
        content_blocks = []
        if message.content:
            content_blocks.append({"type": "text", "text": message.content})
        for call in message.tool_calls or []:
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            content_blocks.append({
                "type":  "tool_use",
                "id":    call.id,
                "name":  call.function.name,
                "input": args,
            })
        return {
            "messages":  [{"role": "assistant", "content": content_blocks}],
            "iteration": state["iteration"] + 1,
        }

    def tool_node(state: AgentState) -> dict:
        """Execute all tool calls requested by the LLM."""
        last_msg   = state["messages"][-1]
        content    = last_msg["content"]
        tool_results = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                fn_name = block["name"]
                fn_args = dict(block["input"])
                # Inject session_id for save_note
                if fn_name == "save_note":
                    fn_args["session_id"] = state.get("session_id", "default")
                fn     = TOOL_FUNCTIONS.get(fn_name)
                try:
                    result = fn(**fn_args) if fn else f"Unknown tool: {fn_name}"
                except TypeError as e:  # model sent wrong arguments - report instead of crashing the graph
                    result = f"Error: bad arguments for {fn_name}: {e}"
                tool_results.append({
                    "type":        "tool_result",
                    "tool_use_id": block["id"],
                    "content":     str(result),
                })
        return {"messages": [{"role": "user", "content": tool_results}]}

    # ── Routing ───────────────────────────────────────────────────────────
    def route(state: AgentState) -> str:
        if state["iteration"] >= MAX_ITERATIONS:
            return END
        last = state["messages"][-1]
        content = last.get("content", [])
        if isinstance(content, list):
            has_tools = any(
                isinstance(b, dict) and b.get("type") == "tool_use"
                for b in content
            )
            return "tools" if has_tools else END
        return END

    # ── Graph ─────────────────────────────────────────────────────────────
    graph = StateGraph(AgentState)
    graph.add_node("llm",   llm_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "llm")

    checkpointer = MemorySaver()
    app          = graph.compile(checkpointer=checkpointer)
    return app, checkpointer


def extract_final_answer(messages: list[dict]) -> str:
    """Extract the last text-only assistant message as the final answer."""
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content", [])
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = [b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text"]
            if texts:
                return "\n".join(texts)
    return "No final answer produced."


def extract_tool_calls(messages: list[dict]) -> list[dict]:
    """Extract tool call records for display in the UI."""
    calls = []
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for block in (msg.get("content") or []):
            if isinstance(block, dict) and block.get("type") == "tool_use":
                calls.append({
                    "tool":   block["name"],
                    "input":  block["input"],
                })
    return calls
