import os

from crewai import LLM, Agent, Task
from dotenv import load_dotenv

load_dotenv()


def create_llm() -> LLM:
    return LLM(
        model=f"openai/{os.getenv('LLM_MODEL', 'nvidia/nemotron-3.5-lightning:free')}",
        api_key=os.environ["OPEN_ROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        max_tokens=1024,
    )


# Each task has a description, an expected_output, and an assigned agent.
def make_tasks(researcher: Agent, writer: Agent, reviewer: Agent) -> tuple[Task, Task, Task]:
    research_task = Task(
        description=(
            "Research the current state of RAG (Retrieval-Augmented Generation). Cover:\n"
            "1. What RAG is and how it works\n"
            "2. The main variants (naive RAG, advanced RAG, modular RAG)\n"
            "3. Common production challenges and how practitioners solve them\n"
            "4. Three real-world use cases with specific results\n"
            "Be specific and factual. Avoid vague generalities."
        ),
        expected_output=(
            "A structured research report in Markdown with: a definition and architecture "
            "overview, the three RAG variants and their differences, three production "
            "challenges with concrete solutions, and three use cases with measurable outcomes."
        ),
        agent=researcher,
    )
    writing_task = Task(
        description=(
            "Using the research report, write a developer guide titled "
            "'Building Production RAG Systems'. Write for senior Python developers, include a "
            "conceptual overview, implementation considerations, and common pitfalls. Use "
            "active voice and concrete examples. Length: 600-800 words."
        ),
        expected_output="A complete, publication-ready developer guide in Markdown format.",
        agent=writer,
        context=[research_task],  # this task receives the research_task output
    )
    review_task = Task(
        description=(
            "Review the developer guide for:\n"
            "1. Technical accuracy - flag incorrect or unsupported claims\n"
            "2. Completeness - identify important missing topics\n"
            "3. Clarity - suggest sections that need rewriting\n"
            "4. Audience fit - check the level suits senior developers\n"
            "Provide structured, specific, actionable feedback."
        ),
        expected_output=(
            "A quality review report with: overall assessment (Ready / Needs Revision), "
            "accuracy issues with corrections, missing content, clarity suggestions, and a final verdict."
        ),
        agent=reviewer,
        context=[writing_task],
    )
    return research_task, writing_task, review_task


def create_agents(llm: LLM) -> tuple[Agent, Agent, Agent]:
    researcher = Agent(
        role="AI Research Analyst",
        goal="Find accurate information on AI topics.",
        backstory="Senior AI research analyst with expertise in LLM systems.",
        llm=llm,
    )
    writer = Agent(
        role="Technical Content Writer",
        goal="Write clear technical content for developers.",
        backstory="Technical writer with a software engineering background.",
        llm=llm,
    )
    reviewer = Agent(
        role="Content Quality Reviewer",
        goal="Ensure content is accurate and publication-ready.",
        backstory="Meticulous editor who reviews technical AI content.",
        llm=llm,
    )
    return researcher, writer, reviewer


if __name__ == "__main__":
    tasks = make_tasks(*create_agents(create_llm()))
    for task in tasks:
        depends_on = [dependency.agent.role for dependency in (task.context or [])]
        print(f"{task.agent.role} | depends on: {depends_on or 'nothing'}")
