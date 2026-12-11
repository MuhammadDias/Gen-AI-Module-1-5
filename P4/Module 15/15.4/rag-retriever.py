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


indexing = load_section("Module 15/15.3/rag-indexer.py")
embed_texts = indexing.embed_texts


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


class RAGRetriever:
    """
    Retrieves relevant chunks from a ChromaDB collection.
    Supports semantic search and metadata pre-filtering.
    """

    def __init__(self, collection):
        self._collection = collection

    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the query and return the top-k most relevant chunks."""
        q_embedding = embed_texts([query])[0]
        query_kwargs: dict = {
            "query_embeddings": [q_embedding],
            "n_results": min(k, self._collection.count()),
            "include": ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            query_kwargs["where"] = metadata_filter
        results = self._collection.query(**query_kwargs)
        chunks = []
        for text, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score in [0, 1]
            similarity = 1 - (dist / 2)
            chunks.append(RetrievedChunk(
                text=text,
                doc_id=meta.get("doc_id", ""),
                chunk_index=meta.get("chunk_index", 0),
                score=round(similarity, 4),
                metadata=meta,
            ))
        return sorted(chunks, key=lambda c: c.score, reverse=True)


if __name__ == "__main__":
    chunking = load_section("Module 15/15.2/chunking-strategies.py")
    indexer = indexing.RAGIndexer("module15_retriever_demo")
    docs = {
        "rag_guide": "RAG retrieves documents at inference time and injects them into the prompt.",
        "finetune_guide": "Fine-tuning updates model weights using task-specific training data.",
        "vector_guide": "Vector databases store embeddings and support fast similarity search.",
    }
    for doc_id, text in docs.items():
        indexer.index_chunks(chunking.fixed_char_chunk(text, doc_id), extra_metadata={"topic": doc_id.split("_")[0]})

    retriever = RAGRetriever(indexer._collection)
    for chunk in retriever.retrieve("How does a model use external documents?", k=3):
        print(f"{chunk.score:.4f}  {chunk.doc_id}: {chunk.text}")

    print("\nWith metadata filter topic == 'vector':")
    for chunk in retriever.retrieve("similarity search", k=3, metadata_filter={"topic": {"$eq": "vector"}}):
        print(f"{chunk.score:.4f}  {chunk.doc_id}: {chunk.text}")
