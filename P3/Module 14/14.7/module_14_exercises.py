from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any, Type

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr


def create_llm(api_key: str | None = None) -> LLM:
    return LLM(
        model=f"openai/{os.getenv('LLM_MODEL', 'nvidia/nemotron-3.5-lightning:free')}",
        api_key=api_key or os.environ["OPEN_ROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        max_tokens=1024,
    )


# Exercise 1: Researcher -> Outline Writer -> Full Writer blog pipeline.
def build_blog_post_crew(llm: LLM, topic: str = "The practical guide to fine-tuning vs RAG") -> Crew:
    researcher = Agent(
        role="Researcher",
        goal="Find the key points a developer must know about a topic.",
        backstory="Analyst who distils technical topics into accurate, well-sourced key points.",
        llm=llm,
        allow_delegation=False,
    )
    outliner = Agent(
        role="Outline Writer",
        goal="Structure key points into a logical blog post outline.",
        backstory="Editor who designs clear section-by-section outlines for technical posts.",
        llm=llm,
        allow_delegation=False,
    )
    full_writer = Agent(
        role="Full Writer",
        goal="Expand an outline into a complete, readable technical blog post.",
        backstory="Technical writer who turns outlines into practical posts with concrete examples.",
        llm=llm,
        allow_delegation=False,
    )

    research = Task(
        description=f"List the 6-8 most important key points about: {topic}.",
        expected_output="A bullet list of key points with one-sentence explanations.",
        agent=researcher,
    )
    outline = Task(
        description="Turn the key points into a blog post outline with a title, intro, 4-5 sections, and conclusion.",
        expected_output="A Markdown outline with headings and bullet notes per section.",
        agent=outliner,
        context=[research],
    )
    post = Task(
        description="Expand every section of the outline into full prose (700-900 words total).",
        expected_output="The final blog post in Markdown.",
        agent=full_writer,
        context=[outline],
    )
    return Crew(agents=[researcher, outliner, full_writer], tasks=[research, outline, post], process=Process.sequential)


# Exercise 2: Developer, Security Reviewer, Performance Reviewer, and Lead.
SAMPLE_SNIPPET = '''
import sqlite3

def find_user(name):
    conn = sqlite3.connect("app.db")
    rows = conn.execute(f"SELECT * FROM users WHERE name = '{name}'").fetchall()
    result = []
    for row in rows:
        if row not in result:
            result.append(row)
    return result
'''


def build_code_review_crew(llm: LLM, code: str = SAMPLE_SNIPPET) -> Crew:
    developer = Agent(
        role="Developer",
        goal="Explain what code does and write an improved version.",
        backstory="Senior Python developer who writes clean, idiomatic code.",
        llm=llm,
    )
    security = Agent(
        role="Security Reviewer",
        goal="Find security vulnerabilities and explain how to fix them.",
        backstory="Application security engineer focused on injection, secrets, and unsafe I/O.",
        llm=llm,
    )
    performance = Agent(
        role="Performance Reviewer",
        goal="Find inefficiencies and resource leaks.",
        backstory="Performance engineer who spots slow algorithms and unclosed resources.",
        llm=llm,
    )
    lead = Agent(
        role="Lead",
        goal="Merge all review feedback into one prioritised final report.",
        backstory="Tech lead who turns review comments into a clear action plan.",
        llm=llm,
    )

    develop = Task(
        description=f"Explain this code and propose an improved version:\n```python\n{code}\n```",
        expected_output="A short explanation and an improved code listing.",
        agent=developer,
    )
    security_review = Task(
        description=f"Review this code for security vulnerabilities:\n```python\n{code}\n```",
        expected_output="A list of vulnerabilities with severity and fixes.",
        agent=security,
        context=[develop],
    )
    performance_review = Task(
        description=f"Review this code for performance issues:\n```python\n{code}\n```",
        expected_output="A list of inefficiencies with suggested fixes.",
        agent=performance,
        context=[develop],
    )
    final_report = Task(
        description="Merge the developer, security, and performance feedback into one report.",
        expected_output="A Markdown report: summary, prioritised issues, and the final recommended code.",
        agent=lead,
        context=[develop, security_review, performance_review],
    )
    return Crew(
        agents=[developer, security, performance, lead],
        tasks=[develop, security_review, performance_review, final_report],
        process=Process.sequential,
    )


# Exercise 3: custom WebSearchTool that wraps a mock search and records its usage.
MOCK_RESULTS = {
    "rag": ["RAG retrieves documents at inference time.", "RAG grounds answers in external sources."],
    "lora": ["LoRA trains small low-rank adapter matrices.", "LoRA adapters are a few MB in size."],
}


def mock_search(query: str) -> list[str]:
    matches = [item for key, items in MOCK_RESULTS.items() if key in query.lower() for item in items]
    return matches or [f"No results for '{query}'."]


class WebSearchInput(BaseModel):
    query: str = Field(description="The search query")


class WebSearchTool(BaseTool):
    name: str = "Web Search"
    description: str = "Search the web and return a list of relevant result snippets."
    args_schema: Type[BaseModel] = WebSearchInput
    _calls: list[str] = PrivateAttr(default_factory=list)

    def _run(self, query: str) -> str:
        self._calls.append(query)
        return "\n".join(f"- {result}" for result in mock_search(query))

    @property
    def calls(self) -> list[str]:
        return list(self._calls)


def build_search_crew(llm: LLM, question: str, tool: WebSearchTool) -> Crew:
    researcher = Agent(
        role="Researcher",
        goal="Answer questions using the Web Search tool, never from memory alone.",
        backstory="Researcher who always checks sources before answering.",
        llm=llm,
        tools=[tool],
    )
    task = Task(
        description=f"Use the Web Search tool to answer: {question}",
        expected_output="A short answer that cites the search results used.",
        agent=researcher,
    )
    return Crew(agents=[researcher], tasks=[task])


def research_with_tool(llm: LLM, question: str) -> dict[str, Any]:
    tool = WebSearchTool()
    answer = build_search_crew(llm, question, tool).kickoff()
    return {"answer": str(answer), "tool_used": bool(tool.calls), "queries": tool.calls}


# Exercise 4: compare Process.sequential and Process.hierarchical on the same 3-task pipeline.
PROCESS_GUIDANCE = {
    "sequential": "Fixed, predictable steps; cheaper and faster; output of one task feeds the next.",
    "hierarchical": "Open-ended work where a manager should decide who does what; more LLM calls and latency.",
}


def build_three_task_crew(llm: LLM, process: Process) -> Crew:
    researcher = Agent(role="Researcher", goal="Gather facts.", backstory="Careful analyst.", llm=llm)
    writer = Agent(role="Writer", goal="Write clear prose.", backstory="Technical writer.", llm=llm)
    editor = Agent(role="Editor", goal="Polish and verify text.", backstory="Meticulous editor.", llm=llm)
    hierarchical = process == Process.hierarchical

    tasks = [
        Task(
            description="List 5 facts about vector databases for RAG.",
            expected_output="5 bullet points.",
            agent=None if hierarchical else researcher,
        ),
        Task(
            description="Write a 200-word explainer from the facts.",
            expected_output="A 200-word explainer.",
            agent=None if hierarchical else writer,
        ),
        Task(
            description="Edit the explainer for accuracy and clarity.",
            expected_output="The final edited explainer.",
            agent=None if hierarchical else editor,
        ),
    ]
    tasks[1].context = [tasks[0]]
    tasks[2].context = [tasks[1]]
    extra = {"manager_llm": llm} if hierarchical else {}
    return Crew(agents=[researcher, writer, editor], tasks=tasks, process=process, **extra)


def compare_processes(
    run: Callable[[Process], Any],
    clock: Callable[[], float] = time.perf_counter,
) -> list[dict[str, Any]]:
    report = []
    for process in (Process.sequential, Process.hierarchical):
        started = clock()
        output = str(run(process))
        report.append(
            {
                "process": process.value,
                "seconds": round(clock() - started, 3),
                "output_words": len(output.split()),
                "output": output,
                "when_to_use": PROCESS_GUIDANCE[process.value],
            }
        )
    return report


def run_live_comparison(llm: LLM) -> list[dict[str, Any]]:
    return compare_processes(lambda process: build_three_task_crew(llm, process).kickoff())


def run_local_tests() -> None:
    llm = create_llm(api_key="test-key-no-requests")

    blog = build_blog_post_crew(llm)
    assert [agent.role for agent in blog.agents] == ["Researcher", "Outline Writer", "Full Writer"]
    assert blog.tasks[2].context == [blog.tasks[1]]

    review = build_code_review_crew(llm)
    assert len(review.agents) == 4
    assert review.tasks[-1].agent.role == "Lead" and len(review.tasks[-1].context) == 3

    tool = WebSearchTool()
    output = tool.run(query="What is RAG?")
    assert "retrieves documents" in output and tool.calls == ["What is RAG?"]
    assert mock_search("unknown topic") == ["No results for 'unknown topic'."]
    search_crew = build_search_crew(llm, "What is LoRA?", tool)
    assert search_crew.agents[0].tools[0] is tool

    for process in (Process.sequential, Process.hierarchical):
        crew = build_three_task_crew(llm, process)
        assert crew.process == process and len(crew.tasks) == 3

    ticks = iter([0.0, 1.5, 2.0, 6.0])
    comparison = compare_processes(lambda process: f"{process.value} output text", clock=ticks.__next__)
    assert [row["process"] for row in comparison] == ["sequential", "hierarchical"]
    assert [row["seconds"] for row in comparison] == [1.5, 4.0]
    assert comparison[0]["output_words"] == 3


if __name__ == "__main__":
    run_local_tests()
    print("Module 14 exercise tests passed (mocked; no API requests).")
