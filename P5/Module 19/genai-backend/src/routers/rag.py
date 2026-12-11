# src/routers/rag.py
import time

from fastapi import APIRouter, HTTPException, Request

from src.config import EMBEDDING_MODEL, NO_REASONING
from src.models.requests import RAGRequest
from src.models.responses import RAGResponse
from src.services.retrieval import get_or_create_collection

router = APIRouter()


@router.post("/rag/query", response_model=RAGResponse)
async def rag_query(request: RAGRequest, req: Request) -> RAGResponse:
    start = time.perf_counter()
    client = req.app.state.llm
    oai = req.app.state.openai

    # 1. Embed query
    emb_resp = await oai.embeddings.create(
        model=EMBEDDING_MODEL,
        input=[request.query],
    )
    q_vector = emb_resp.data[0].embedding

    # 2. Retrieve from ChromaDB (stored in app state)
    collection = getattr(req.app.state, "chroma_collections", {}).get(
        request.collection_name
    )
    if collection is None:
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{request.collection_name}' not found.",
        )
    query_kwargs: dict = {
        "query_embeddings": [q_vector],
        "n_results": min(request.k, collection.count()),
        "include": ["documents", "distances", "metadatas"],
    }
    if request.metadata_filter:
        query_kwargs["where"] = request.metadata_filter
    results = collection.query(**query_kwargs)
    chunks = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    if not chunks:
        return RAGResponse(
            answer="No relevant documents found.",
            sources=[], chunks_used=0,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )

    # 3. Build context
    context = "\n\n---\n\n".join(
        f"[Source: {(m or {}).get('source', 'unknown')}]\n{chunk}"
        for chunk, m in zip(chunks, metas)
    )

    # 4. Generate
    response = await client.chat.completions.create(
        model=request.model,
        max_tokens=1024,
        extra_body=NO_REASONING,
        messages=[
            {"role": "system", "content": """Answer the question using ONLY the provided context.
If the context is insufficient, say so clearly. Do not hallucinate."""},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {request.query}"},
        ],
    )
    sources = [
        {"text": chunk[:100], "score": round(1 - dist / 2, 4), **(meta or {})}
        for chunk, dist, meta in zip(chunks, dists, metas)
    ]
    return RAGResponse(
        answer=response.choices[0].message.content or "",
        sources=sources,
        chunks_used=len(chunks),
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
    )


@router.post("/rag/index")
async def index_documents(req: Request, body: dict) -> dict:
    """
    Index documents into a named collection.
    Body: {"collection_name": str, "documents": [{"text": str, "metadata": dict}]}
    """
    collection_name = body.get("collection_name", "default")
    documents = body.get("documents", [])
    if not documents:
        raise HTTPException(status_code=400, detail="No documents provided.")

    col = get_or_create_collection(req.app, collection_name)
    oai = req.app.state.openai
    texts = [d["text"] for d in documents]
    # ChromaDB rejects empty metadata dicts, so pass None for documents without metadata
    metas = [d.get("metadata") or None for d in documents]

    # Embed in batch
    emb_resp = await oai.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    embeddings = [e.embedding for e in sorted(emb_resp.data, key=lambda x: x.index)]
    col.add(
        ids=[f"{collection_name}_{i}_{hash(t) % 10**8}" for i, t in enumerate(texts)],
        documents=texts,
        embeddings=embeddings,
        metadatas=metas if any(metas) else None,
    )
    return {"indexed": len(documents), "collection": collection_name, "total": col.count()}
