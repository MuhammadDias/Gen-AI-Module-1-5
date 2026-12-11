import importlib.util
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def load_section(relative_path: str):
    """Load an earlier section file (folder/file names contain spaces and hyphens)."""
    path = Path(__file__).resolve().parents[2] / relative_path
    name = "p4_" + "".join(ch if ch.isalnum() else "_" for ch in relative_path)
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


Message = load_section("Module 17/17.2/window-memory.py").Message

# Book uses Anthropic (claude-haiku-4-5); here the summary model is called through OpenRouter.
client = OpenAI(
    api_key=os.environ["OPEN_ROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
)


class SummaryMemory:
    """
    Maintains a sliding window of recent messages plus a compressed
    summary of older context. When the window overflows, the oldest
    turns are summarised and appended to the running summary.
    """

    def __init__(
        self,
        max_recent_turns: int = 6,
        summary_model: str = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning:free"),
    ):
        self.max_recent = max_recent_turns
        self.summary_model = summary_model
        self._recent: list[Message] = []
        self._summary: str = ""

    def add(self, role: str, content: str) -> None:
        self._recent.append(Message(role=role, content=content))
        if len(self._recent) > self.max_recent * 2:
            # Compress the oldest half
            to_compress = self._recent[:self.max_recent]
            self._recent = self._recent[self.max_recent:]
            self._summary = self._compress(to_compress)

    def _compress(self, messages: list[Message]) -> str:
        """Summarise a list of messages into a single paragraph."""
        formatted = "\n".join(
            f"{m.role.upper()}: {m.content}" for m in messages
        )
        new_summary_prompt = f"""Summarise this conversation segment concisely (2-3 sentences).
Preserve key facts, decisions, and user preferences. Omit pleasantries.

{f"Previous summary: {self._summary}" if self._summary else ""}

Conversation segment:
{formatted}"""
        response = client.chat.completions.create(
            model=self.summary_model,
            max_tokens=256,
            extra_body={"reasoning": {"enabled": False}},
            messages=[{"role": "user", "content": new_summary_prompt}],
        )
        return response.choices[0].message.content.strip()

    def get_messages(self, system_prompt: str = "") -> list[dict]:
        """Build API message list with summary prepended to system."""
        result = []
        effective_system = system_prompt
        if self._summary:
            effective_system += f"\n\nConversation summary so far:\n{self._summary}"
        if effective_system:
            result.append({"role": "system", "content": effective_system.strip()})
        result.extend(
            {"role": m.role, "content": m.content} for m in self._recent
        )
        return result

    def stats(self) -> dict:
        return {
            "recent_messages": len(self._recent),
            "summary_chars": len(self._summary),
            "has_summary": bool(self._summary),
        }


if __name__ == "__main__":
    memory = SummaryMemory(max_recent_turns=2)
    turns = [
        ("user", "Hi, I'm Dana and I'm building a support chatbot for an online bookshop."),
        ("assistant", "Nice to meet you, Dana! What should the chatbot handle?"),
        ("user", "Order status, returns, and book recommendations. Budget is tight."),
        ("assistant", "Then a small model with RAG over your FAQ will keep costs low."),
        ("user", "I prefer Python and want to self-host the vector database."),
        ("assistant", "ChromaDB is a good fit: it is Python-native and runs locally."),
    ]
    for role, content in turns:
        memory.add(role, content)
        print(memory.stats())

    print("\nMessages sent to the LLM:")
    for message in memory.get_messages(system_prompt="You are a helpful AI assistant."):
        print(f"  [{message['role']}] {message['content']}")
