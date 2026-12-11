import os

from crewai import LLM, Agent
from dotenv import load_dotenv

load_dotenv()


def create_llm() -> LLM:
    # CrewAI 1.x uses its own LLM class; the "openai/" prefix + base_url targets OpenRouter.
    return LLM(
        model=f"openai/{os.getenv('LLM_MODEL', 'nvidia/nemotron-3.5-lightning:free')}",
        api_key=os.environ["OPEN_ROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        max_tokens=1024,
    )


def create_agents(llm: LLM) -> tuple[Agent, Agent, Agent]:
    researcher = Agent(
        role="AI Research Analyst",
        goal="Find accurate and up-to-date information on AI topics.",
        backstory=(
            "You are a senior AI research analyst with 10 years of experience reading and "
            "synthesising academic papers, technical blogs, and release notes. You are known "
            "for being precise, citing sources, and never making things up."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,  # this agent does not delegate to others
        max_iter=5,  # max reasoning iterations before stopping
    )
    writer = Agent(
        role="Technical Content Writer",
        goal="Write clear, accurate, and engaging technical content for developers.",
        backstory=(
            "You are a technical writer with a background in software engineering. You turn "
            "complex AI concepts into practical, well-structured guides using active voice, "
            "concrete examples, and minimal jargon."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )
    reviewer = Agent(
        role="Content Quality Reviewer",
        goal="Ensure content is accurate, complete, and publication-ready.",
        backstory=(
            "You are a meticulous editor who reviews technical content for accuracy, clarity, "
            "and completeness. You check facts, flag unsupported claims, and make sure the "
            "writing matches the target audience's level."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=True,  # reviewer can delegate back to the writer for revisions
    )
    return researcher, writer, reviewer


if __name__ == "__main__":
    for agent in create_agents(create_llm()):
        print(f"{agent.role} | delegation={agent.allow_delegation} | goal: {agent.goal}")
