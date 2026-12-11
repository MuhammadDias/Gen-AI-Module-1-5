# src/services/retrieval.py - ChromaDB collections kept in app state
import chromadb
from fastapi import FastAPI


def get_or_create_collection(app: FastAPI, name: str):
    # Lazy-init ChromaDB collections in app state
    if not hasattr(app.state, "chroma_collections"):
        app.state.chroma_client = chromadb.Client()
        app.state.chroma_collections = {}
    if name not in app.state.chroma_collections:
        app.state.chroma_collections[name] = app.state.chroma_client.get_or_create_collection(
            name, metadata={"hnsw:space": "cosine"}
        )
    return app.state.chroma_collections[name]
