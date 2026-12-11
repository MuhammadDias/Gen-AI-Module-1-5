from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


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


window_module = load_section("Module 17/17.2/window-memory.py")
session_module = load_section("Module 17/17.5/persistent-session.py")
WindowMemory = window_module.WindowMemory
PersistentSession = session_module.PersistentSession


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


# Exercise 1: HybridMemory = WindowMemory (recency) + VectorMemory (long-term relevance)
class HybridMemory:
    def __init__(self, vector_memory: Any, max_turns: int = 3, relevant_k: int = 3) -> None:
        self.window = WindowMemory(max_turns=max_turns)
        self.vector = vector_memory  # anything with add_turn(role, content) and recall(query, k)
        self.relevant_k = relevant_k

    def add(self, role: str, content: str) -> None:
        self.window.add(role, content)
        self.vector.add_turn(role, content)

    def build_messages(self, query: str, system_prompt: str = "") -> list[dict]:
        recent = self.window.get_messages()
        recent_texts = {m["content"] for m in recent}
        recalled = [
            m for m in self.vector.recall(query, k=self.relevant_k + len(recent))
            if m["content"] not in recent_texts  # deduplicate turns already in the window
        ][: self.relevant_k]
        system = system_prompt
        if recalled:
            recalled.sort(key=lambda m: m.get("timestamp", 0))
            memory_lines = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in recalled)
            system = f"{system}\n\nRelevant earlier conversation:\n{memory_lines}".strip()
        messages = [{"role": "system", "content": system}] if system else []
        return messages + recent + [{"role": "user", "content": query}]


class KeywordVectorMemory:
    """Mock VectorMemory: ranks stored turns by shared words (no embeddings)."""

    def __init__(self) -> None:
        self.turns: list[dict] = []

    def add_turn(self, role: str, content: str) -> None:
        self.turns.append({"role": role, "content": content, "timestamp": len(self.turns)})

    def recall(self, query: str, k: int = 5) -> list[dict]:
        words = {w.strip("?.,!").lower() for w in query.split() if len(w) > 3}
        scored = [
            (len(words & {w.strip("?.,!").lower() for w in t["content"].split()}), t) for t in self.turns
        ]
        return [t for score, t in sorted(scored, key=lambda pair: pair[0], reverse=True) if score > 0][:k]


# Exercise 2: automatic entity extraction in the conversation loop
class EntityAwareChat:
    def __init__(
        self,
        reply: Callable[[list[dict]], str],
        entity_memory: Any,
        base_system: str = "You are a helpful assistant.",
    ) -> None:
        self.reply = reply  # messages -> assistant text
        self.entities = entity_memory  # EntityMemory from 17.4 (or a mock)
        self.base_system = base_system
        self.history: list[dict] = []
        self.system_prompts: list[str] = []

    def system_prompt(self) -> str:
        facts = [entity.to_context_string() for entity in self.entities.get_all_entities()]
        if not facts:
            return self.base_system
        return self.base_system + "\n\nKnown entities:\n" + "\n".join(f"- {fact}" for fact in facts)

    def send(self, user_message: str) -> str:
        system = self.system_prompt()
        self.system_prompts.append(system)
        messages = [{"role": "system", "content": system}, *self.history, {"role": "user", "content": user_message}]
        answer = self.reply(messages)
        self.history += [{"role": "user", "content": user_message}, {"role": "assistant", "content": answer}]
        # After each assistant response, extract entities from the full exchange.
        self.entities.extract_and_update(f"USER: {user_message}\nASSISTANT: {answer}", role="exchange")
        return answer


# Exercise 3: PersistentSession.search_history with cosine similarity in Python
@dataclass
class SearchablePersistentSession(PersistentSession):
    embed_fn: Optional[Callable[[list[str]], list[list[float]]]] = None

    def __post_init__(self):
        super().__post_init__()
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS message_embeddings (
                   message_id INTEGER PRIMARY KEY,
                   embedding  TEXT NOT NULL
               )"""
        )
        self._conn.commit()

    def add_message(self, role: str, content: str) -> None:
        super().add_message(role, content)
        if self.embed_fn is not None:
            message_id = self._conn.execute("SELECT last_insert_rowid()").fetchone()[0]
            vector = self.embed_fn([content])[0]
            self._conn.execute(
                "INSERT INTO message_embeddings (message_id, embedding) VALUES (?, ?)",
                (message_id, json.dumps(vector)),
            )
            self._conn.commit()

    def search_history(self, query: str, k: int = 3) -> list[dict]:
        if self.embed_fn is None:
            raise RuntimeError("search_history needs an embed_fn")
        rows = self._conn.execute(
            """SELECT m.role, m.content, e.embedding FROM messages m
               JOIN message_embeddings e ON e.message_id = m.id
               WHERE m.session_id = ?""",
            (self.session_id,),
        ).fetchall()
        q_vec = self.embed_fn([query])[0]
        scored = [
            {"role": role, "content": content, "similarity": round(cosine(q_vec, json.loads(vec)), 4)}
            for role, content, vec in rows
        ]
        return sorted(scored, key=lambda item: item["similarity"], reverse=True)[:k]


# Exercise 4: multi-user MemoryManager
class MemoryManager:
    def __init__(self, db_path: str, max_history: int = 50) -> None:
        self.db_path = db_path
        self.max_history = max_history
        self._sessions: dict[str, PersistentSession] = {}

    def session(self, user_id: str) -> PersistentSession:
        if user_id not in self._sessions:
            self._sessions[user_id] = PersistentSession(self.db_path, session_id=user_id)
        return self._sessions[user_id]

    def add_message(self, user_id: str, role: str, content: str) -> None:
        session = self.session(user_id)
        session.add_message(role, content)
        overflow = session.message_count() - self.max_history
        if overflow > 0:
            session._conn.execute(
                """DELETE FROM messages WHERE id IN (
                       SELECT id FROM messages WHERE session_id = ? ORDER BY timestamp, id LIMIT ?)""",
                (user_id, overflow),
            )
            session._conn.commit()

    def export_session(self, user_id: str) -> str:
        session = self.session(user_id)
        return json.dumps(
            {
                "user_id": user_id,
                "messages": session.get_recent_messages(n=self.max_history),
                "entities": session.get_entities(),
                "summary": session.load_summary(),
            },
            indent=2,
        )

    def close(self) -> None:
        for session in self._sessions.values():
            session.close()
        self._sessions.clear()


def _keyword_embedder(texts: list[str]) -> list[list[float]]:
    vocabulary = ["vector", "database", "chromadb", "pinecone", "embedding", "chunk", "llm", "hallucination", "cost"]
    return [[float(text.lower().count(word)) for word in vocabulary] for text in texts]


CONVERSATION = [
    ("user", "I'm building a RAG system. What vector database should I use?"),
    ("assistant", "For development, start with ChromaDB. For production, consider Pinecone or Weaviate."),
    ("user", "What embedding model do you recommend?"),
    ("assistant", "text-embedding-3-small is a great balance of quality and cost."),
    ("user", "How should I chunk my documents?"),
    ("assistant", "Use recursive splitting with chunk_size=512 and overlap=64."),
    ("user", "I'm worried about hallucination."),
    ("assistant", "Add a faithfulness check after generation using LLM-as-judge."),
]


def run_local_tests() -> None:
    print("Exercise 1: HybridMemory (window of 2 turns + 3 relevant past turns, mock vector memory)")
    hybrid = HybridMemory(KeywordVectorMemory(), max_turns=2, relevant_k=3)
    for role, content in CONVERSATION:
        hybrid.add(role, content)
    messages = hybrid.build_messages("Which database did you suggest for production?", "You are helpful.")
    for m in messages:
        print(f"  [{m['role']}] {m['content'][:110]}")
    contents = [m["content"] for m in messages[1:]]
    assert len(contents) == len(set(contents)) and "ChromaDB" in messages[0]["content"]

    print("\nExercise 2: entity extraction after every exchange (mock extractor)")
    entity_module = load_section("Module 17/17.4/entity-memory.py")

    class MockEntityMemory:
        def __init__(self) -> None:
            self.store: dict[str, Any] = {}

        def extract_and_update(self, text: str, role: str) -> list[str]:
            if "Alice" in text:
                self.store.setdefault("Alice", entity_module.Entity("Alice", "PERSON")).update({"role": "ML engineer"})
            if "ChromaDB" in text:
                self.store.setdefault("ChromaDB", entity_module.Entity("ChromaDB", "PRODUCT")).update({"use": "vector db"})
            return list(self.store)

        def get_all_entities(self) -> list[Any]:
            return list(self.store.values())

    chat = EntityAwareChat(lambda msgs: "Noted. ChromaDB works well locally.", MockEntityMemory())
    chat.send("Alice is our ML engineer.")
    chat.send("What should she use?")
    print(f"  System prompt for turn 1: {chat.system_prompts[0]!r}")
    print(f"  System prompt for turn 2: {chat.system_prompts[1]!r}")
    assert "Alice (PERSON)" in chat.system_prompts[1] and "ChromaDB" in chat.system_prompts[1]

    with tempfile.TemporaryDirectory() as directory:
        db = str(Path(directory) / "memory.db")

        print("\nExercise 3: search_history with Python cosine similarity (mock embedder)")
        session = SearchablePersistentSession(db, session_id="alice", embed_fn=_keyword_embedder)
        for role, content in CONVERSATION:
            session.add_message(role, content)
        hits = session.search_history("Which vector database?", k=2)
        for hit in hits:
            print(f"  [{hit['similarity']}] {hit['role']}: {hit['content']}")
        assert "vector database" in hits[0]["content"]
        session.close()

        print("\nExercise 4: MemoryManager with a 4-message cap per user")
        manager = MemoryManager(db, max_history=4)
        for i in range(6):
            manager.add_message("bob", "user", f"bob message {i}")
        manager.add_message("carol", "user", "carol message 0")
        exported = json.loads(manager.export_session("bob"))
        print(f"  bob keeps: {[m['content'] for m in exported['messages']]}")
        print(f"  carol has: {manager.session('carol').message_count()} message(s)")
        assert [m["content"] for m in exported["messages"]] == [f"bob message {i}" for i in range(2, 6)]
        manager.close()


def run_api_exercises() -> None:
    vector_module = load_section("Module 17/17.6/vector-memory.py")
    entity_module = load_section("Module 17/17.4/entity-memory.py")
    openai_client = entity_module.client

    # ChromaDB keeps its files locked on Windows, so the temporary folder may not be deletable.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        print("\nExercise 1 (live): HybridMemory with real VectorMemory")
        hybrid = HybridMemory(vector_module.VectorMemory("hybrid_demo", persist_dir=directory), max_turns=2)
        for role, content in CONVERSATION:
            hybrid.add(role, content)
        for m in hybrid.build_messages("Remind me which vector database you suggested.", "You are helpful."):
            print(f"  [{m['role']}] {m['content'][:110]}")
        del hybrid

        print("\nExercise 3 (live): search_history with text-embedding-3-small")
        session = SearchablePersistentSession(
            str(Path(directory) / "memory.db"), session_id="alice", embed_fn=vector_module.embed
        )
        for role, content in CONVERSATION:
            session.add_message(role, content)
        for hit in session.search_history("What did we discuss about making answers trustworthy?"):
            print(f"  [{hit['similarity']}] {hit['role']}: {hit['content']}")
        session.close()

    print("\nExercise 2 (live): EntityAwareChat with LLM replies + EntityMemory extraction")

    def reply(messages: list[dict]) -> str:
        response = openai_client.chat.completions.create(
            model=entity_module.LLM_MODEL,
            max_tokens=256,
            extra_body={"reasoning": {"enabled": False}},
            messages=messages,
        )
        return response.choices[0].message.content

    chat = EntityAwareChat(reply, entity_module.EntityMemory())
    for message in ("Hi, I'm Alice, the ML lead at DataFlow AI.", "We use ChromaDB in development.", "What do you know about me?"):
        print(f"  USER: {message}\n  ASSISTANT: {chat.send(message)}")
    print(f"  Last system prompt:\n{chat.system_prompts[-1]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Module 17 exercises")
    parser.add_argument(
        "--run-api-exercises",
        action="store_true",
        help="Run the exercises against real embeddings and the LLM via OpenRouter (uses API quota).",
    )
    arguments = parser.parse_args()
    run_local_tests()
    print("\nLocal Module 17 exercise tests passed.")
    if arguments.run_api_exercises:
        run_api_exercises()
    else:
        print("Use --run-api-exercises to run the exercises against the real API.")
