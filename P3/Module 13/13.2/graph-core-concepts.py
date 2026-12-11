import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph


class AgentState(TypedDict):
    # The reducer (operator.add) appends new messages instead of overwriting them.
    messages: Annotated[list[str], operator.add]
    step_count: int
    final_answer: str


def think(state: AgentState) -> dict:
    step = state["step_count"] + 1
    return {"messages": [f"Step {step}: analysing the problem..."], "step_count": step}


def answer(state: AgentState) -> dict:
    return {"final_answer": f"Based on {state['step_count']} steps of analysis, the answer is X."}


def should_continue(state: AgentState) -> str:
    return "think" if state["step_count"] < 2 else "answer"


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("think", think)
    graph.add_node("answer", answer)
    graph.add_edge(START, "think")
    graph.add_conditional_edges("think", should_continue, {"think": "think", "answer": "answer"})
    graph.add_edge("answer", END)
    return graph.compile()


if __name__ == "__main__":
    app = build_graph()
    result = app.invoke({"messages": [], "step_count": 0, "final_answer": ""})
    print("Messages:", result["messages"])
    print("Answer:  ", result["final_answer"])
