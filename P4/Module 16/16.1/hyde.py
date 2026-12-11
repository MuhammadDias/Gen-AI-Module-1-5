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


indexing = load_section("Module 15/15.3/rag-indexer.py")
retrieval = load_section("Module 15/15.4/rag-retriever.py")
embed_texts = indexing.embed_texts
RetrievedChunk = retrieval.RetrievedChunk

# Book uses an Anthropic client (claude-sonnet-4-5); here the LLM call goes through OpenRouter.
client = OpenAI(
    api_key=os.environ["OPEN_ROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
)
LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning:free")


def generate_hypothetical_document(query: str) -> str:
    """
    Ask the LLM to write a short passage that WOULD answer this query.
    This passage is then used for retrieval instead of the query itself.
    """
    response = client.chat.completions.create(
        model=LLM_MODEL,
        max_tokens=300,
        extra_body={"reasoning": {"enabled": False}},
        messages=[
            {
                "role": "system",
                "content": """Write a short, factual passage (3-5 sentences) that would directly answer
the given question. Write as if you are the ideal document that should be retrieved.
Be specific and informative. Do not say 'this passage' - just write the content.""",
            },
            {"role": "user", "content": f"Question: {query}"},
        ],
    )
    return response.choices[0].message.content


def hyde_retrieve(
    query: str,
    retriever: "retrieval.RAGRetriever",
    k: int = 5,
    use_both: bool = True,
) -> list[RetrievedChunk]:
    """
    HyDE retrieval:
    1. Generate a hypothetical answer document
    2. Embed the hypothesis
    3. Retrieve using the hypothesis embedding
    If use_both=True, also retrieve with the original query and merge results.
    """
    # Generate hypothesis
    hypothesis = generate_hypothetical_document(query)
    print(f"Hypothesis: {hypothesis[:100]}...")

    # Embed hypothesis for retrieval
    h_embedding = embed_texts([hypothesis])[0]
    q_embedding = embed_texts([query])[0]

    # Retrieve with hypothesis embedding
    h_results = retriever._collection.query(
        query_embeddings=[h_embedding], n_results=k,
        include=["documents", "distances", "metadatas"]
    )
    chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    for text, dist, meta in zip(
        h_results["documents"][0],
        h_results["distances"][0],
        h_results["metadatas"][0],
    ):
        chunk_id = f"{meta.get('doc_id')}__{text[:30]}"
        if chunk_id not in seen_ids:
            seen_ids.add(chunk_id)
            chunks.append(RetrievedChunk(
                text=text, doc_id=meta.get("doc_id", ""),
                chunk_index=meta.get("chunk_index", 0),
                score=round(1 - dist / 2, 4), metadata=meta,
            ))

    if use_both:
        # Also retrieve with original query and add unique results
        q_results = retriever._collection.query(
            query_embeddings=[q_embedding], n_results=k,
            include=["documents", "distances", "metadatas"]
        )
        for text, dist, meta in zip(
            q_results["documents"][0],
            q_results["distances"][0],
            q_results["metadatas"][0],
        ):
            chunk_id = f"{meta.get('doc_id')}__{text[:30]}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                chunks.append(RetrievedChunk(
                    text=text, doc_id=meta.get("doc_id", ""),
                    chunk_index=meta.get("chunk_index", 0),
                    score=round(1 - dist / 2, 4), metadata=meta,
                ))
    return sorted(chunks, key=lambda c: c.score, reverse=True)[:k]


if __name__ == "__main__":
    chunking = load_section("Module 15/15.2/chunking-strategies.py")
    indexer = indexing.RAGIndexer("module16_hyde_demo")
    docs = {
        "stale_index": "If new documents are added but never embedded, the vector store becomes stale "
                       "and the system keeps answering from outdated content. Schedule re-indexing jobs.",
        "chunk_size": "Chunks of 256-512 tokens with 10-15% overlap work well for dense technical text.",
        "rerank": "Rerankers rescore the top candidates with a cross-encoder or an LLM to improve precision.",
    }
    for doc_id, text in docs.items():
        indexer.index_chunks(chunking.fixed_char_chunk(text, doc_id, chunk_size=400))
    retriever = retrieval.RAGRetriever(indexer._collection)

    query = "Why does my chatbot keep giving old answers after I upload new files?"
    print("Direct retrieval:")
    for chunk in retriever.retrieve(query, k=3):
        print(f"  [{chunk.score}] {chunk.doc_id}")
    print("\nHyDE retrieval:")
    for chunk in hyde_retrieve(query, retriever, k=3):
        print(f"  [{chunk.score}] {chunk.doc_id}")
