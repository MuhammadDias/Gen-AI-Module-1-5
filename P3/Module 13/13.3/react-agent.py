import ast
import json
import math
import operator
import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

load_dotenv()

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {name: getattr(math, name) for name in ("sqrt", "log", "log10", "exp", "ceil", "floor")}
_FUNCTIONS.update({"abs": abs, "round": round})


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        return _BINARY_OPS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS:
        return _FUNCTIONS[node.func.id](*(_evaluate(arg) for arg in node.args))
    raise ValueError("Unsupported expression")


# Tools ----------------------------------------------------------------------
def calculator(expression: str) -> str:
    """Evaluate a math expression without using eval()."""
    try:
        return str(_evaluate(ast.parse(expression, mode="eval")))
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError) as error:
        return f"Error: {error}"


def token_cost_lookup(model: str) -> str:
    """Return the USD cost per 1M tokens for a model."""
    costs = {
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
        "claude-haiku-4-5": {"input": 0.80, "output": 4.00},
    }
    if model not in costs:
        return f"Unknown model: {model}. Known: {list(costs)}"
    price = costs[model]
    return json.dumps({"model": model, "input_per_1M": price["input"], "output_per_1M": price["output"]})


TOOLS = {"calculator": calculator, "token_cost_lookup": token_cost_lookup}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a mathematical expression. Use Python math syntax.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "Math expression"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "token_cost_lookup",
            "description": "Look up the cost per 1M tokens for an LLM model.",
            "parameters": {
                "type": "object",
                "properties": {"model": {"type": "string", "description": "Model identifier"}},
                "required": ["model"],
            },
        },
    },
]

SYSTEM = SystemMessage(
    content=(
        "You are a helpful AI assistant with two tools: calculator for math and "
        "token_cost_lookup for LLM pricing. Always use tools for calculations or "
        "pricing lookups. Think step by step."
    )
)


class ReActState(TypedDict):
    messages: Annotated[list, operator.add]


def create_model():
    return ChatOpenAI(
        model=os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning:free"),
        api_key=os.environ["OPEN_ROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        extra_body={"reasoning": {"enabled": False}},  # skip hidden reasoning so max_tokens go to the answer
        max_tokens=512,
    ).bind_tools(TOOL_SCHEMAS)


def build_agent(llm):
    def agent_node(state: ReActState) -> dict:
        return {"messages": [llm.invoke([SYSTEM, *state["messages"]])]}

    def tool_node(state: ReActState) -> dict:
        results = []
        for call in state["messages"][-1].tool_calls:
            tool = TOOLS.get(call["name"])
            output = tool(**call["args"]) if tool else f"Unknown tool: {call['name']}"
            results.append(ToolMessage(content=output, tool_call_id=call["id"]))
        return {"messages": results}

    def should_use_tools(state: ReActState) -> str:
        return "tools" if getattr(state["messages"][-1], "tool_calls", None) else END

    graph = StateGraph(ReActState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_use_tools, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()


def main() -> None:
    agent = build_agent(create_model())
    question = (
        "I'm running a pipeline that processes 10,000 requests per day. Each request "
        "uses 800 input tokens and 300 output tokens with gpt-4o. What is my daily cost in USD?"
    )
    result = agent.invoke({"messages": [HumanMessage(content=question)]})
    for message in result["messages"]:
        if isinstance(message, AIMessage) and message.tool_calls:
            print("Tool calls:", [(call["name"], call["args"]) for call in message.tool_calls])
        elif isinstance(message, ToolMessage):
            print("Tool result:", message.content)
    print("Final answer:\n", result["messages"][-1].content)


if __name__ == "__main__":
    main()
