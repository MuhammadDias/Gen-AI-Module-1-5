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

# Book: OpenAI(api_key=OPENAI_API_KEY) + "gpt-4o-mini"; here an OpenRouter model is used.
client = OpenAI(
    api_key=os.environ["OPEN_ROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
)
LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning:free")
NO_REASONING = {"reasoning": {"enabled": False}}  # skip hidden reasoning so max_tokens go to the answer


def llm_rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int = 3,
) -> list[RetrievedChunk]:
    """
    Use an LLM to score each candidate chunk's relevance to the query.
    More accurate than embedding similarity but ~5-10x more expensive.
    Use for top-k=20 → rerank → return top-3.
    """
    if not chunks:
        return []
    # Format candidates for scoring
    candidate_texts = "\n\n".join(
        f"[Candidate {i+1}]\n{chunk.text}"
        for i, chunk in enumerate(chunks)
    )
    prompt = f"""Score each candidate's relevance to the query on a scale of 0-10.
Return ONLY a JSON array of integers, one per candidate, in order.

Query: {query}

Candidates:
{candidate_texts}

Return format: [score1, score2, ...]"""

    response = client.chat.completions.create(
        model=LLM_MODEL,  # cheap model fine for scoring
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        extra_body=NO_REASONING,
        messages=[
            {"role": "system", "content": "Return only valid JSON."},
            {"role": "user", "content": prompt},
        ],
    )
    try:
        raw = json.loads(response.choices[0].message.content)
        # Handle both {"scores": [...]} and [...] formats
        scores = raw if isinstance(raw, list) else list(raw.values())[0]
        scores = [float(s) for s in scores]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        # Fall back to original order if parsing fails
        return chunks[:top_k]

    # Apply LLM scores and sort
    scored = [
        (chunk, llm_score)
        for chunk, llm_score in zip(chunks, scores)
    ]
    scored.sort(key=lambda x: x[1], reverse=True)

    # Return top_k chunks with updated scores
    reranked = []
    for chunk, llm_score in scored[:top_k]:
        chunk.score = llm_score / 10.0  # normalise to [0, 1]
        reranked.append(chunk)
    return reranked


# Retrieval pipeline with reranking
def retrieve_and_rerank(
    query: str,
    retriever: "retrieval.RAGRetriever",
    first_pass_k: int = 10,
    final_k: int = 3,
) -> list[RetrievedChunk]:
    """Two-stage retrieval: fetch more than needed, then rerank."""
    candidates = retriever.retrieve(query, k=first_pass_k)
    if len(candidates) <= final_k:
        return candidates
    return llm_rerank(query, candidates, top_k=final_k)


if __name__ == "__main__":
    candidates = [
        RetrievedChunk("Fine-tuning updates model weights with labelled data.", "ft", 0, 0.81, {}),
        RetrievedChunk("RAG retrieves documents at inference time and adds them to the prompt.", "rag", 0, 0.79, {}),
        RetrievedChunk("Python lists are mutable sequences.", "python", 0, 0.70, {}),
        RetrievedChunk("Retrieved context grounds the LLM answer and reduces hallucination.", "rag", 1, 0.68, {}),
    ]
    query = "How does RAG reduce hallucinations?"
    print("Before rerank:", [(c.doc_id, c.chunk_index, c.score) for c in candidates])
    reranked = llm_rerank(query, candidates, top_k=2)
    print("After rerank: ", [(c.doc_id, c.chunk_index, c.score) for c in reranked])
    for chunk in reranked:
        print(" -", chunk.text)
