import importlib.util
import json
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


retrieval = load_section("Module 15/15.4/rag-retriever.py")
RetrievedChunk = retrieval.RetrievedChunk

# Book: OpenAI(api_key=OPENAI_API_KEY) + "gpt-4o"; here an OpenRouter model is used.
client = OpenAI(
    api_key=os.environ["OPEN_ROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
)
LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning:free")


def extract_follow_up_queries(
    original_question: str,
    retrieved_context: str,
    answer_so_far: str,
) -> list[str]:
    """
    After a first retrieval round, ask the LLM if additional queries
    are needed to fully answer the question.
    """
    response = client.chat.completions.create(
        model=LLM_MODEL,
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        extra_body={"reasoning": {"enabled": False}},
        messages=[
            {
                "role": "system",
                "content": """Analyse whether the retrieved context fully answers the question.
If additional information is needed, return follow-up search queries.
Return JSON:
{"needs_more": true|false, "follow_up_queries": ["query1", "query2"]}""",
            },
            {
                "role": "user",
                "content": f"""Original question: {original_question}

Retrieved context:
{retrieved_context}

Partial answer: {answer_so_far}

Does the context fully answer the question? If not, what else needs to be retrieved?""",
            },
        ],
    )
    return json.loads(response.choices[0].message.content)


def multi_hop_rag(
    question: str,
    retriever: "retrieval.RAGRetriever",
    max_hops: int = 3,
    k_per_hop: int = 3,
) -> dict:
    """
    Multi-hop RAG: iteratively retrieve and check if more context is needed.
    Hop 1: Retrieve for original question
    Hop 2+: Use LLM to decide if more retrieval is needed and what to search for
    """
    all_chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    queries_used = [question]

    for hop in range(max_hops):
        current_query = queries_used[-1]
        new_chunks = retriever.retrieve(current_query, k=k_per_hop)
        for chunk in new_chunks:
            chunk_id = f"{chunk.doc_id}_{chunk.chunk_index}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                all_chunks.append(chunk)

        if hop == max_hops - 1:
            break  # last hop - skip follow-up check

        # Check if we need another hop
        context_so_far = "\n\n".join(c.text for c in all_chunks)
        check = extract_follow_up_queries(
            original_question=question,
            retrieved_context=context_so_far[:2000],  # truncate for the check
            answer_so_far="[not yet generated]",
        )
        if not check.get("needs_more") or not check.get("follow_up_queries"):
            break
        next_query = check["follow_up_queries"][0]
        queries_used.append(next_query)
        print(f"  Hop {hop + 2}: searching for '{next_query}'")

    return {
        "chunks": all_chunks,
        "hops": len(queries_used),
        "queries_used": queries_used,
    }


if __name__ == "__main__":
    chunking = load_section("Module 15/15.2/chunking-strategies.py")
    indexing = load_section("Module 15/15.3/rag-indexer.py")
    indexer = indexing.RAGIndexer("module16_multihop_demo")
    docs = {
        "atlas": "Project Atlas is an internal search tool. It stores its embeddings in ChromaDB.",
        "chroma": "ChromaDB is an open-source vector database. It was founded by Jeff Huber and Anton Troynikov.",
        "pinecone": "Pinecone is a managed vector database service founded by Edo Liberty.",
        "weaviate": "Weaviate is an open-source vector database that supports hybrid search.",
    }
    for doc_id, text in docs.items():
        indexer.index_chunks(chunking.fixed_char_chunk(text, doc_id))
    retriever = retrieval.RAGRetriever(indexer._collection)

    result = multi_hop_rag("Who founded the vector database used by Project Atlas?", retriever, k_per_hop=1)
    print(f"Hops: {result['hops']}")
    print(f"Queries used: {result['queries_used']}")
    for chunk in result["chunks"]:
        print(f"  [{chunk.doc_id}] {chunk.text}")
