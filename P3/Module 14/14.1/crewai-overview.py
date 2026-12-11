"""CrewAI orchestrates several role-based agents that collaborate on a shared goal."""

CONCEPTS = {
    "Agent": "A specialist (researcher, writer, reviewer) with a role, goal, backstory, and tools",
    "Task": "A concrete piece of work with a description, expected output, and assigned agent",
    "Crew": "A team of agents that runs tasks sequentially or under a manager (hierarchical)",
}

USE_CASES = [
    "Content pipelines (research -> write -> review)",
    "Multi-step research workflows",
    "Code review loops",
    "Any process where distinct specialised roles add clarity and quality",
]


if __name__ == "__main__":
    for name, meaning in CONCEPTS.items():
        print(f"{name}: {meaning}")
    print("\nWhen to use CrewAI:")
    for use_case in USE_CASES:
        print(f"- {use_case}")
