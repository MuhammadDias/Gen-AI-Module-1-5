import json
from typing import Type

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

PRICING = {
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
}

CONTEXT_WINDOWS = {
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "claude-sonnet-4-5": 200_000,
    "claude-opus-4-5": 200_000,
    "gemini-1.5-pro": 1_000_000,
}


class TokenCostCalculatorInput(BaseModel):
    model: str = Field(description="LLM model name, e.g. 'gpt-4o'")
    input_tokens: int = Field(description="Number of input tokens")
    output_tokens: int = Field(description="Number of output tokens")


class TokenCostCalculator(BaseTool):
    name: str = "Token Cost Calculator"
    description: str = "Calculate the USD cost of an LLM API call given model name and token counts."
    args_schema: Type[BaseModel] = TokenCostCalculatorInput

    def _run(self, model: str, input_tokens: int, output_tokens: int) -> str:
        if model not in PRICING:
            return f"Unknown model: {model}"
        price = PRICING[model]
        cost = (input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000
        return json.dumps(
            {
                "model": model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": round(cost, 6),
            }
        )


class ModelContextLookupInput(BaseModel):
    model: str = Field(description="LLM model name")


class ModelContextLookup(BaseTool):
    name: str = "Model Context Window Lookup"
    description: str = "Look up the context window size (in tokens) of an LLM."
    args_schema: Type[BaseModel] = ModelContextLookupInput

    def _run(self, model: str) -> str:
        return json.dumps({"model": model, "context_window_tokens": CONTEXT_WINDOWS.get(model, "Unknown")})


cost_tool = TokenCostCalculator()
context_tool = ModelContextLookup()


if __name__ == "__main__":
    # Tools can be called directly before wiring them to an agent.
    print(cost_tool.run(model="gpt-4o", input_tokens=800, output_tokens=300))
    print(cost_tool.run(model="unknown-model", input_tokens=1, output_tokens=1))
    print(context_tool.run(model="claude-sonnet-4-5"))
