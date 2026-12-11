"""RAG has three stages; a problem in each stage degrades the final answer differently."""

import sys

sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252 (no box-drawing chars)

ARCHITECTURE = """
┌────────────────────────────────────────────────────────────┐
│                     INDEXING (offline)                      │
│  Raw documents → Chunk → Embed → Store in vector database   │
└────────────────────────────────────────────────────────────┘
                              ↓
┌────────────────────────────────────────────────────────────┐
│                    RETRIEVAL (online)                       │
│  Query → Embed query → Search → Rerank → Select top-k       │
└────────────────────────────────────────────────────────────┘
                              ↓
┌────────────────────────────────────────────────────────────┐
│                   GENERATION (online)                       │
│  [System + Retrieved context + Query] → LLM → Answer        │
└────────────────────────────────────────────────────────────┘
"""

FAILURE_MODES = {
    "Retrieval failure": "the right document is not returned (wrong chunk size, poor embedding, no metadata filter)",
    "Context too long": "too many retrieved chunks overflow the context window or dilute the signal",
    "Hallucination": "the LLM ignores the retrieved context and answers from training data",
    "Stale index": "the vector store has not been updated with new documents",
}


if __name__ == "__main__":
    print(ARCHITECTURE)
    print("Common failure modes:")
    for name, cause in FAILURE_MODES.items():
        print(f"- {name}: {cause}")
