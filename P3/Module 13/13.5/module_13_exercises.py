from __future__ import annotations

import operator
import re
from collections.abc import Callable, Sequence
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph


# Exercise 1: research agent with web_search (mock), summarise (LLM), and save_note tools.
MOCK_SEARCH_RESULTS = {
    "rag": [
        "RAG retrieves relevant documents at inference time and adds them to the prompt.",
        "RAG reduces hallucinations by grounding answers in external sources.",
        "Common RAG stores include ChromaDB, Pinecone, and Weaviate.",
    ],
}


def web_search(query: str) -> list[str]:
    for keyword, results in MOCK_SEARCH_RESULTS.items():
        if keyword in query.lower():
            return list(results)
    return [f"No indexed results for '{query}'."]


class ResearchState(TypedDict):
    topic: str
    findings: list[str]
    summary: str
    notes: Annotated[list[dict[str, Any]], operator.add]


def build_research_agent(
    summarise: Callable[[str], str],
    search: Callable[[str], list[str]] = web_search,
):
    def search_node(state: ResearchState) -> dict:
        return {"findings": search(state["topic"])}

    def summarise_node(state: ResearchState) -> dict:
        return {"summary": summarise("\n".join(state["findings"]))}

    def save_note(state: ResearchState) -> dict:
        note = {
            "topic": state["topic"],
            "summary": state["summary"],
            "sources": len(state["findings"]),
        }
        return {"notes": [note]}

    graph = StateGraph(ResearchState)
    graph.add_node("web_search", search_node)
    graph.add_node("summarise", summarise_node)
    graph.add_node("save_note", save_note)
    graph.add_edge(START, "web_search")
    graph.add_edge("web_search", "summarise")
    graph.add_edge("summarise", "save_note")
    graph.add_edge("save_note", END)
    return graph.compile()


def llm_summariser(llm: Any) -> Callable[[str], str]:
    return lambda text: llm.invoke(f"Summarise these findings in 2 sentences:\n{text}").content


# Exercise 2: ReAct agent that stops after a maximum number of tool calls.
STEP_LIMIT_MESSAGE = "Reached step limit."


class LimitedReActState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    tool_calls_made: int


def build_limited_react_agent(
    llm: Any,
    tools: dict[str, Callable[..., str]],
    max_tool_calls: int = 8,
):
    if max_tool_calls < 1:
        raise ValueError("max_tool_calls must be at least 1")

    def agent_node(state: LimitedReActState) -> dict:
        return {"messages": [llm.invoke(state["messages"])]}

    def tool_node(state: LimitedReActState) -> dict:
        calls = state["messages"][-1].tool_calls
        results = []
        for call in calls:
            tool = tools.get(call["name"])
            output = tool(**call["args"]) if tool else f"Unknown tool: {call['name']}"
            results.append(ToolMessage(content=str(output), tool_call_id=call["id"]))
        return {"messages": results, "tool_calls_made": state["tool_calls_made"] + len(calls)}

    def stop_node(_state: LimitedReActState) -> dict:
        return {"messages": [AIMessage(content=STEP_LIMIT_MESSAGE)]}

    def route_after_agent(state: LimitedReActState) -> str:
        calls = getattr(state["messages"][-1], "tool_calls", None)
        if not calls:
            return END
        if state["tool_calls_made"] + len(calls) > max_tool_calls:
            return "stop"
        return "tools"

    graph = StateGraph(LimitedReActState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("stop", stop_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "stop": "stop", END: END})
    graph.add_edge("tools", "agent")
    graph.add_edge("stop", END)
    return graph.compile()


# Exercise 3: PlanAndExecute agent with planner and executor nodes.
def parse_numbered_steps(text: str) -> list[str]:
    steps = [match.strip() for match in re.findall(r"^\s*\d+[.)]\s*(.+)$", text, re.MULTILINE)]
    if not steps:
        raise ValueError("The planner must return a numbered list of steps")
    return steps


class PlanExecuteState(TypedDict):
    goal: str
    steps: list[str]
    current_step: int
    results: Annotated[list[str], operator.add]


def build_plan_and_execute_agent(
    plan: Callable[[str], str],
    execute_step: Callable[[str], str],
):
    def planner(state: PlanExecuteState) -> dict:
        return {"steps": parse_numbered_steps(plan(state["goal"])), "current_step": 0}

    def executor(state: PlanExecuteState) -> dict:
        index = state["current_step"]
        step = state["steps"][index]
        return {"results": [f"{index + 1}. {step} -> {execute_step(step)}"], "current_step": index + 1}

    def has_more_steps(state: PlanExecuteState) -> str:
        return "executor" if state["current_step"] < len(state["steps"]) else END

    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner)
    graph.add_node("executor", executor)
    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", has_more_steps, {"executor": "executor", END: END})
    graph.add_conditional_edges("executor", has_more_steps, {"executor": "executor", END: END})
    return graph.compile()


# Exercise 4: multi-turn agent that keeps memory across invocations via MemorySaver.
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]


def build_memory_agent(llm: Any, checkpointer: MemorySaver | None = None):
    def chat_node(state: ChatState) -> dict:
        return {"messages": [llm.invoke(state["messages"])]}

    graph = StateGraph(ChatState)
    graph.add_node("chat", chat_node)
    graph.add_edge(START, "chat")
    graph.add_edge("chat", END)
    return graph.compile(checkpointer=checkpointer or MemorySaver())


def chat_turn(agent: Any, thread_id: str, text: str) -> str:
    config = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke({"messages": [HumanMessage(content=text)]}, config=config)
    return result["messages"][-1].content


class _ScriptedLLM:
    def __init__(self, responder: Callable[[Sequence[Any]], AIMessage]) -> None:
        self.responder = responder
        self.calls = 0

    def invoke(self, messages: Sequence[Any]) -> AIMessage:
        self.calls += 1
        return self.responder(messages)


def run_local_tests() -> None:
    research = build_research_agent(summarise=lambda text: f"{len(text.splitlines())} findings about RAG.")
    researched = research.invoke({"topic": "RAG systems", "findings": [], "summary": "", "notes": []})
    assert researched["notes"] == [
        {"topic": "RAG systems", "summary": "3 findings about RAG.", "sources": 3}
    ]

    looping_llm = _ScriptedLLM(
        lambda messages: AIMessage(
            content="",
            tool_calls=[{"name": "echo", "args": {"text": "x"}, "id": f"call-{len(messages)}"}],
        )
    )
    limited = build_limited_react_agent(looping_llm, {"echo": lambda text: text}, max_tool_calls=8)
    stopped = limited.invoke({"messages": [HumanMessage(content="loop")], "tool_calls_made": 0})
    assert stopped["tool_calls_made"] == 8
    assert stopped["messages"][-1].content == STEP_LIMIT_MESSAGE

    finishing_llm = _ScriptedLLM(lambda _messages: AIMessage(content="done"))
    finished = build_limited_react_agent(finishing_llm, {}).invoke(
        {"messages": [HumanMessage(content="hi")], "tool_calls_made": 0}
    )
    assert finished["messages"][-1].content == "done"

    assert parse_numbered_steps("1. Search\n2) Summarise\nnotes\n3. Save") == ["Search", "Summarise", "Save"]
    plan_execute = build_plan_and_execute_agent(
        plan=lambda _goal: "1. Search docs\n2. Summarise docs",
        execute_step=lambda step: step.upper(),
    )
    executed = plan_execute.invoke({"goal": "Explain RAG", "steps": [], "current_step": 0, "results": []})
    assert executed["current_step"] == 2
    assert executed["results"] == ["1. Search docs -> SEARCH DOCS", "2. Summarise docs -> SUMMARISE DOCS"]

    def remember(messages: Sequence[Any]) -> AIMessage:
        human_texts = [message.content for message in messages if isinstance(message, HumanMessage)]
        return AIMessage(content=f"Earlier you said: {human_texts[0]}")

    memory_agent = build_memory_agent(_ScriptedLLM(remember))
    chat_turn(memory_agent, "user-1", "My name is Ada.")
    assert chat_turn(memory_agent, "user-1", "What is my name?") == "Earlier you said: My name is Ada."
    assert chat_turn(memory_agent, "user-2", "Hello") == "Earlier you said: Hello"


if __name__ == "__main__":
    run_local_tests()
    print("Module 13 exercise tests passed (mocked; no API requests).")
