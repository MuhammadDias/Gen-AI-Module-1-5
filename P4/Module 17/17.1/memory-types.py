"""LLMs have no memory between API calls - every call starts blank. Memory is your responsibility."""

MEMORY_TYPES = [
    ("Window memory", "Last N message turns", "Most conversational apps"),
    ("Summary memory", "Compressed older context", "Long conversations, cost reduction"),
    ("Entity memory", "Facts about named entities", "Customer service, personal assistants"),
    ("Vector memory", "Semantically searchable history", "Research assistants, large history"),
]


if __name__ == "__main__":
    print(f"{'Type':<16}{'What it stores':<34}When to use")
    print("-" * 90)
    for memory_type, stores, when in MEMORY_TYPES:
        print(f"{memory_type:<16}{stores:<34}{when}")
