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


chunking = load_section("Module 15/15.2/chunking-strategies.py")
indexing = load_section("Module 15/15.3/rag-indexer.py")
retrieval = load_section("Module 15/15.4/rag-retriever.py")
prompting = load_section("Module 15/15.5/rag-prompt-builder.py")
reranking = load_section("Module 15/15.6/llm-reranking.py")

Chunk = chunking.Chunk
fixed_char_chunk = chunking.fixed_char_chunk
recursive_split = chunking.recursive_split
sentence_chunk = chunking.sentence_chunk
RAGPromptBuilder = prompting.RAGPromptBuilder
retrieve_and_rerank = reranking.retrieve_and_rerank

# Book uses separate OpenAI + Anthropic clients; both are replaced by one OpenRouter client.
openai_client = OpenAI(
    api_key=os.environ["OPEN_ROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
)
LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning:free")


class RAGPipeline:
    """
    Complete RAG pipeline: index → retrieve → rerank → generate.
    """

    def __init__(
        self,
        indexer: "indexing.RAGIndexer",
        retriever: "retrieval.RAGRetriever",
        use_reranking: bool = False,
        first_pass_k: int = 10,
        final_k: int = 3,
    ):
        self.indexer = indexer
        self.retriever = retriever
        self.prompt_builder = RAGPromptBuilder()
        self.use_reranking = use_reranking
        self.first_pass_k = first_pass_k
        self.final_k = final_k

    def add_documents(
        self,
        texts: list[str],
        doc_ids: list[str],
        strategy: str = "recursive",
        **chunk_kwargs,
    ) -> None:
        """Chunk, embed, and index a list of documents."""
        all_chunks: list[Chunk] = []
        for text, doc_id in zip(texts, doc_ids):
            if strategy == "fixed":
                chunks = fixed_char_chunk(text, doc_id, **chunk_kwargs)
            elif strategy == "sentence":
                chunks = sentence_chunk(text, doc_id, **chunk_kwargs)
            else:
                chunks = recursive_split(text, doc_id, **chunk_kwargs)
            all_chunks.extend(chunks)
        self.indexer.index_chunks(all_chunks)

    def query(
        self,
        question: str,
        metadata_filter: dict | None = None,
        model: str = LLM_MODEL,  # book default: "claude-sonnet-4-5"
    ) -> dict:
        """Full RAG query: retrieve → (rerank) → generate → return."""
        # 1. Retrieve
        if self.use_reranking:
            chunks = retrieve_and_rerank(
                question, self.retriever,
                first_pass_k=self.first_pass_k,
                final_k=self.final_k,
            )
        else:
            chunks = self.retriever.retrieve(
                question, k=self.final_k, metadata_filter=metadata_filter
            )

        # 2. Build prompt
        system, user = self.prompt_builder.build(question, chunks)

        # 3. Generate (the book's Claude branch and OpenAI branch both go through OpenRouter)
        response = openai_client.chat.completions.create(
            model=model,
            max_tokens=1024,
            extra_body={"reasoning": {"enabled": False}},
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        answer = response.choices[0].message.content

        return {
            "question": question,
            "answer": answer,
            "sources": [{"doc_id": c.doc_id, "score": c.score} for c in chunks],
            "chunks_used": len(chunks),
        }


if __name__ == "__main__":
    indexer = indexing.RAGIndexer("module15_pipeline_demo")
    retriever = retrieval.RAGRetriever(indexer._collection)
    pipeline = RAGPipeline(indexer, retriever, use_reranking=True, first_pass_k=5, final_k=2)
    pipeline.add_documents(
        texts=[
            "RAG stands for Retrieval-Augmented Generation. It retrieves relevant documents at "
            "inference time and injects them into the prompt, so the model can answer questions "
            "about private or recent data.",
            "Chunking splits long documents into smaller pieces. A chunk size of 256-512 tokens with "
            "10-15% overlap works well for technical text.",
            "Reranking uses an LLM or cross-encoder to rescore candidate chunks. It is slower than "
            "embedding similarity but more precise.",
        ],
        doc_ids=["rag_intro", "chunking", "reranking"],
        strategy="sentence",
        sentences_per_chunk=2,
        overlap_sentences=0,
    )
    for question in ("What chunk size should I use?", "Who won the 2022 World Cup?"):
        result = pipeline.query(question)
        print(f"\nQ: {result['question']}")
        print(f"A: {result['answer']}")
        print(f"Sources: {result['sources']}")
