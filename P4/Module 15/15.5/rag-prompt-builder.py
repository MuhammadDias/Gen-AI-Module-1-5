import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path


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


RetrievedChunk = load_section("Module 15/15.4/rag-retriever.py").RetrievedChunk


@dataclass
class RAGPromptBuilder:
    """
    Assembles the final prompt from a query and retrieved chunks.
    Handles context window budgeting and citation markers.
    """

    system_template: str = """You are a helpful assistant. Answer the user's question
using ONLY the provided context. If the context does not contain enough information
to answer, say "I don't have enough information to answer that."
Do not make up facts. Do not use knowledge outside the provided context."""
    max_context_chars: int = 8000  # rough proxy for token budget

    def build(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        min_score: float = 0.3,
    ) -> tuple[str, str]:
        """
        Returns (system_prompt, user_message).
        Filters low-score chunks and respects context budget.
        """
        # Filter by minimum relevance score
        relevant = [c for c in chunks if c.score >= min_score]
        if not relevant:
            context = "No relevant context found."
        else:
            # Build context with source labels, respect char budget
            context_parts = []
            total_chars = 0
            for i, chunk in enumerate(relevant):
                source_label = f"[Source {i+1}: {chunk.doc_id}, chunk {chunk.chunk_index}]"
                block = f"{source_label}\n{chunk.text}"
                if total_chars + len(block) > self.max_context_chars:
                    break
                context_parts.append(block)
                total_chars += len(block)
            context = "\n\n---\n\n".join(context_parts)

        user_message = f"""Context:
{context}

---

Question: {query}"""
        return self.system_template, user_message


if __name__ == "__main__":
    # Usage
    builder = RAGPromptBuilder()
    chunks = [
        RetrievedChunk("RAG retrieves documents at inference time.", "guide", 0, 0.92, {}),
        RetrievedChunk("Chunking splits documents into embeddable pieces.", "guide", 1, 0.78, {}),
    ]
    system, user = builder.build("How does RAG handle long documents?", chunks)
    print("System:", system[:80], "...")
    print("\nUser:", user[:200], "...")
