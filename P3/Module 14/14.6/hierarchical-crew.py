import os

from crewai import LLM, Agent, Crew, Process, Task
from dotenv import load_dotenv

load_dotenv()


def create_llm() -> LLM:
    return LLM(
        model=f"openai/{os.getenv('LLM_MODEL', 'nvidia/nemotron-3.5-lightning:free')}",
        api_key=os.environ["OPEN_ROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        max_tokens=1024,
    )


def build_crew(llm: LLM) -> Crew:
    # The manager coordinates the workers and decides who handles each piece of work.
    manager = Agent(
        role="AI Content Production Manager",
        goal="Coordinate a team to produce high-quality AI content efficiently.",
        backstory=(
            "You are an experienced content production manager who breaks down projects, "
            "assigns work to the right specialist, and ensures quality before publication."
        ),
        llm=llm,
        allow_delegation=True,
        verbose=False,
    )
    researcher = Agent(
        role="AI Research Analyst",
        goal="Research AI topics thoroughly.",
        backstory="Senior researcher specialising in LLM systems and RAG.",
        llm=llm,
        verbose=False,
    )
    writer = Agent(
        role="Technical Writer",
        goal="Write developer-focused technical content.",
        backstory="Technical writer with Python and ML experience.",
        llm=llm,
        verbose=False,
    )

    # In a hierarchical crew the task is not pinned to a worker: the manager delegates it.
    main_task = Task(
        description=(
            "Produce a complete technical brief on 'Vector Databases for RAG in Production'. "
            "Include: what they are, how to choose one, and three implementation best practices."
        ),
        expected_output="A structured technical brief in Markdown, 400-500 words.",
    )

    # CrewAI requires the manager_agent to be passed separately, not inside agents=[...].
    return Crew(
        agents=[researcher, writer],
        tasks=[main_task],
        process=Process.hierarchical,
        manager_agent=manager,
        verbose=False,
    )


if __name__ == "__main__":
    print(build_crew(create_llm()).kickoff())
