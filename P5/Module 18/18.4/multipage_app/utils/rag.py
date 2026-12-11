# utils/rag.py - retrieval helpers shared by the RAG page
import chromadb
import streamlit as st

from utils.clients import get_openai_client


@st.cache_resource
def get_vector_store():
    client = chromadb.Client()
    return client.get_or_create_collection("multipage_docs", metadata={"hnsw:space": "cosine"})


def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


def embed(texts: list[str]) -> list[list[float]]:
    resp = get_openai_client().embeddings.create(model="openai/text-embedding-3-small", input=texts)
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]


def index_document(text: str, filename: str) -> int:
    collection = get_vector_store()
    chunks = chunk_text(text)
    if not chunks:
        return 0
    collection.upsert(
        ids=[f"{filename}_chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embed(chunks),
        metadatas=[{"filename": filename, "chunk": i} for i in range(len(chunks))],
    )
    return len(chunks)


def retrieve(query: str, k: int = 4) -> list[str]:
    collection = get_vector_store()
    if collection.count() == 0:
        return []
    results = collection.query(
        query_embeddings=[embed([query])[0]],
        n_results=min(k, collection.count()),
        include=["documents"],
    )
    return results["documents"][0]
