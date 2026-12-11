import json
import os
from typing import Type

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import BaseTool
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


def create_llm() -> LLM:
    return LLM(
        model=f"openai/{os.getenv('LLM_MODEL', 'nvidia/nemotron-3.5-lightning:free')}",
        api_key=os.environ["OPEN_ROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        max_tokens=1024,
    )


class TokenCostInput(BaseModel):
    model: str = Field(description="LLM model name, e.g. 'gpt-4o'")
    input_tokens: int = Field(description="Number of input tokens")
    output_tokens: int = Field(description="Number of output tokens")


class TokenCostCalculator(BaseTool):
    name: str = "Token Cost Calculator"
    description: str = "Calculate the USD cost of an LLM API call given model name and token counts."
    args_schema: Type[BaseModel] = TokenCostInput

    def _run(self, model: str, input_tokens: int, output_tokens: int) -> str:
        pricing = {"gpt-4o": (2.50, 10.00), "gpt-4o-mini": (0.15, 0.60), "claude-sonnet-4-5": (3.00, 15.00)}
        if model not in pricing:
            return f"Unknown model: {model}"
        input_price, output_price = pricing[model]
        cost = (input_tokens * input_price + output_tokens * output_price) / 1_000_000
        return json.dumps({"model": model, "cost_usd": round(cost, 6)})


class ContextInput(BaseModel):
    model: str = Field(description="LLM model name")


class ModelContextLookup(BaseTool):
    name: str = "Model Context Window Lookup"
    description: str = "Look up the context window size (in tokens) of an LLM."
    args_schema: Type[BaseModel] = ContextInput

    def _run(self, model: str) -> str:
        windows = {"gpt-4o": 128_000, "gpt-4o-mini": 128_000, "claude-sonnet-4-5": 200_000}
        return json.dumps({"model": model, "context_window_tokens": windows.get(model, "Unknown")})


def build_crew(llm: LLM) -> Crew:
    researcher = Agent(
        role="AI Research Analyst",
        goal="Find accurate information on AI topics.",
        backstory="Senior AI research analyst with expertise in LLM systems.",
        llm=llm,
        tools=[ModelContextLookup()],  # can look up context windows
        verbose=False,
        max_iter=5,
    )
    writer = Agent(
        role="Technical Content Writer",
        goal="Write clear technical content for developers.",
        backstory="Technical writer with a software engineering background.",
        llm=llm,
        tools=[TokenCostCalculator()],  # can look up costs for examples
        verbose=False,
        max_iter=5,
    )
    reviewer = Agent(
        role="Content Quality Reviewer",
        goal="Ensure content is accurate and publication-ready.",
        backstory="Meticulous editor who reviews technical AI content.",
        llm=llm,
        verbose=False,
        max_iter=5,
    )

    research_task = Task(
        description="Research how RAG works, its main variants, and two production challenges with solutions.",
        expected_output="A concise Markdown research report with headers.",
        agent=researcher,
    )
    writing_task = Task(
        description=(
            "Using the research, write a 300-400 word developer guide titled "
            "'Building Production RAG Systems' for senior Python developers."
        ),
        expected_output="A publication-ready developer guide in Markdown.",
        agent=writer,
        context=[research_task],
    )
    review_task = Task(
        description="Review the guide for accuracy, completeness, clarity, and audience fit.",
        expected_output="A review with an overall verdict (Ready / Needs Revision) and specific feedback.",
        agent=reviewer,
        context=[writing_task],
    )

    return Crew(
        agents=[researcher, writer, reviewer],
        tasks=[research_task, writing_task, review_task],
        process=Process.sequential,  # tasks run in order; Process.hierarchical is manager-led
        verbose=False,
        memory=False,  # True enables cross-task memory (requires embeddings)
    )


def main() -> None:
    crew = build_crew(create_llm())
    result = crew.kickoff()
    print("=== CREW OUTPUT ===")
    print(result)

    print("\n=== TASK OUTPUTS ===")
    for task in crew.tasks:
        print(f"\n--- {task.agent.role} ---")
        if task.output:
            print(str(task.output)[:200], "...")


if __name__ == "__main__":
    main()
