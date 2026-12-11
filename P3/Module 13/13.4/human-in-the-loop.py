import operator
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph


class ReviewState(TypedDict):
    plan: str
    approved: bool
    result: str
    messages: Annotated[list[str], operator.add]


def plan_node(state: ReviewState) -> dict:
    plan = "Step 1: Query vector DB. Step 2: Summarise results. Step 3: Format response."
    return {"plan": plan, "messages": [f"Plan created: {plan}"]}


def execute_node(state: ReviewState) -> dict:
    if not state["approved"]:
        return {"result": "Execution skipped - plan not approved.", "messages": ["Skipped."]}
    return {"result": "Pipeline executed successfully.", "messages": ["Executed."]}


def build_app():
    graph = StateGraph(ReviewState)
    graph.add_node("plan", plan_node)
    graph.add_node("execute", execute_node)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "execute")
    graph.add_edge("execute", END)
    # MemorySaver keeps checkpoints in memory (use a SQLite/Postgres saver in production).
    # interrupt_before pauses the graph right before the "execute" node runs.
    return graph.compile(checkpointer=MemorySaver(), interrupt_before=["execute"])


def run_review(approve: bool, thread_id: str) -> dict:
    app = build_app()
    config = {"configurable": {"thread_id": thread_id}}

    state = app.invoke(
        {"plan": "", "approved": False, "result": "", "messages": []},
        config=config,
    )
    print("Plan:", state["plan"])
    print("Paused before:", app.get_state(config).next)

    # The human decision is written into the saved checkpoint, then the graph resumes.
    app.update_state(config, {"approved": approve})
    return app.invoke(None, config=config)


if __name__ == "__main__":
    approved = run_review(approve=True, thread_id="review-session-1")
    print("Result:", approved["result"])
    print("Messages:", approved["messages"])

    rejected = run_review(approve=False, thread_id="review-session-2")
    print("Result:", rejected["result"])
