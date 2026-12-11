from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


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
Chunk = chunking.Chunk


def chunk_text(text: str, doc_id: str, strategy: str, chunk_size: int, overlap: int) -> list[Chunk]:
    if strategy == "fixed":
        return chunking.fixed_char_chunk(text, doc_id, chunk_size=chunk_size, overlap=overlap)
    if strategy == "sentence":
        return chunking.sentence_chunk(text, doc_id)
    if strategy == "recursive":
        return chunking.recursive_split(text, doc_id, chunk_size=chunk_size, overlap=overlap)
    raise ValueError(f"Unknown chunk strategy: {strategy}")


# Exercise 1: ingestion CLI
# python module_15_exercises.py ingest --input-dir ./docs --chunk-strategy recursive --chunk-size 400 --overlap 50
def ingest_directory(
    input_dir: str | Path,
    index_chunks: Callable[[list[Chunk], dict], None],
    chunk_strategy: str = "recursive",
    chunk_size: int = 400,
    overlap: int = 50,
) -> dict[str, int]:
    """Scan .txt and .md files, chunk each one, and hand the chunks to an indexer."""
    directory = Path(input_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Input directory not found: {directory}")
    report: dict[str, int] = {}
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in {".txt", ".md"} or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        doc_id = path.relative_to(directory).as_posix()
        chunks = chunk_text(text, doc_id, chunk_strategy, chunk_size, overlap)
        index_chunks(chunks, {"source": path.name, "file_type": path.suffix.lower().lstrip(".")})
        report[doc_id] = len(chunks)
    return report


def build_ingest_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest .txt/.md files into ChromaDB")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--chunk-strategy", choices=["fixed", "recursive", "sentence"], default="recursive")
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--collection", default="documents")
    return parser


def run_ingest_cli(argv: Sequence[str]) -> None:
    args = build_ingest_parser().parse_args(argv)
    indexer = load_section("Module 15/15.3/rag-indexer.py").RAGIndexer(args.collection)
    report = ingest_directory(
        args.input_dir,
        index_chunks=lambda chunks, meta: indexer.index_chunks(chunks, extra_metadata=meta),
        chunk_strategy=args.chunk_strategy,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
    for doc_id, count in report.items():
        print(f"{doc_id}: {count} chunks")
    print(f"Collection '{args.collection}' now holds {indexer.count} chunks.")


# Exercise 2: chunk quality scoring
@dataclass
class ChunkQuality:
    chunk: Chunk
    avg_sentence_length: float
    vocabulary_richness: float
    ends_mid_sentence: bool
    score: float


class ChunkQualityScorer:
    """Scores chunks on sentence length, vocabulary richness, and clean sentence endings."""

    def __init__(self, ideal_sentence_words: tuple[int, int] = (8, 30), threshold: float = 0.6) -> None:
        self.ideal_low, self.ideal_high = ideal_sentence_words
        self.threshold = threshold

    def score(self, chunk: Chunk) -> ChunkQuality:
        text = chunk.text.strip()
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        words = re.findall(r"[A-Za-z0-9']+", text.lower())
        avg_len = len(words) / len(sentences) if sentences else 0.0
        richness = len(set(words)) / len(words) if words else 0.0
        ends_mid = not text.endswith((".", "!", "?", '"', "'"))

        if self.ideal_low <= avg_len <= self.ideal_high:
            length_score = 1.0
        elif avg_len < self.ideal_low:
            length_score = avg_len / self.ideal_low
        else:
            length_score = max(0.0, 1 - (avg_len - self.ideal_high) / self.ideal_high)
        # A chunk cut mid-sentence loses half its score, however rich its vocabulary is.
        ending_factor = 0.5 if ends_mid else 1.0
        total = round((0.5 * length_score + 0.5 * richness) * ending_factor, 3)
        return ChunkQuality(chunk, round(avg_len, 2), round(richness, 3), ends_mid, total)

    def filter(self, chunks: Sequence[Chunk]) -> tuple[list[Chunk], list[ChunkQuality]]:
        reports = [self.score(chunk) for chunk in chunks]
        kept = [report.chunk for report in reports if report.score >= self.threshold]
        return kept, reports


# Exercise 3: compare chunk sizes by Precision@3
CORPUS = {
    "rag": (
        "Retrieval-Augmented Generation combines a retriever with a generator. The retriever searches a "
        "knowledge base for passages related to the question. The generator then writes an answer grounded "
        "in those passages. Because documents are fetched at inference time, RAG can answer questions about "
        "private data without retraining the model. A common failure is retrieving the wrong passage, which "
        "usually comes from poor chunking or a weak embedding model. Another failure is a stale index that "
        "has not been refreshed after documents change. Teams often add reranking to improve precision."
    ),
    "chunking": (
        "Chunking splits long documents into smaller pieces before embedding. Fixed-size chunking is fast "
        "but may cut sentences in half. Recursive splitting tries paragraphs first, then sentences, then words. "
        "Sentence-aware chunking groups a fixed number of sentences together. An overlap of ten to fifteen "
        "percent keeps context at the boundaries between chunks. Technical documentation works well with "
        "chunks of four hundred to six hundred characters. Short question and answer pairs prefer small chunks."
    ),
    "embeddings": (
        "An embedding is a vector of numbers that captures the meaning of text. Similar texts produce vectors "
        "that point in similar directions. Cosine similarity measures the angle between two vectors and ignores "
        "their length. The text-embedding-3-small model returns vectors with 1536 dimensions. Embeddings are "
        "computed once at indexing time and stored in a vector database. Queries are embedded with the same "
        "model so that both live in the same vector space."
    ),
    "vectordb": (
        "A vector database stores embeddings and answers nearest-neighbour queries quickly. ChromaDB runs "
        "locally and persists collections to disk. Pinecone is a managed cloud service that scales to billions "
        "of vectors. Weaviate supports hybrid search that mixes keyword and vector scores. Most vector databases "
        "use an HNSW index for approximate nearest-neighbour search. Metadata filters restrict a search to "
        "documents with matching attributes such as source or date."
    ),
    "finetuning": (
        "Fine-tuning updates the weights of a pretrained model using task-specific examples. LoRA trains small "
        "low-rank adapter matrices instead of every weight, which saves memory. A LoRA adapter is often only a "
        "few megabytes in size. Fine-tuning teaches style and format well but is a poor way to add fresh facts. "
        "For knowledge that changes often, retrieval is cheaper and easier to update than retraining. Training "
        "data quality matters more than the number of epochs."
    ),
}

QA_PAIRS = [
    ("What does the retriever do in RAG?", "rag", "searches a knowledge base"),
    ("Why does a RAG index go stale?", "rag", "stale index"),
    ("Which chunking method may cut sentences in half?", "chunking", "fixed-size chunking"),
    ("How much overlap should chunks have?", "chunking", "ten to fifteen percent"),
    ("How many dimensions does text-embedding-3-small return?", "embeddings", "1536 dimensions"),
    ("What does cosine similarity measure?", "embeddings", "angle between two vectors"),
    ("Which vector database supports hybrid search?", "vectordb", "weaviate"),
    ("Which index do vector databases use for nearest neighbours?", "vectordb", "hnsw"),
    ("How big is a LoRA adapter?", "finetuning", "few megabytes"),
    ("Is fine-tuning good for adding fresh facts?", "finetuning", "poor way to add fresh facts"),
]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def precision_at_k(retrieved: Sequence[Chunk], doc_id: str, k: int = 3) -> float:
    """Share of the top-k chunks that come from the hand-labelled source document."""
    return sum(1 for chunk in retrieved[:k] if chunk.doc_id == doc_id) / k


def answer_hit_at_k(retrieved: Sequence[Chunk], answer: str, k: int = 3) -> float:
    """1.0 when any top-k chunk contains the labelled answer phrase."""
    return float(any(answer.lower() in chunk.text.lower() for chunk in retrieved[:k]))


def evaluate_chunk_sizes(
    embed: Callable[[list[str]], list[list[float]]],
    sizes: Sequence[int] = (256, 512, 1024),
    corpus: dict[str, str] = CORPUS,
    qa_pairs: Sequence[tuple[str, str, str]] = QA_PAIRS,
    overlap_ratio: float = 0.12,
) -> list[dict[str, Any]]:
    report = []
    for size in sizes:
        chunks = [
            chunk
            for doc_id, text in corpus.items()
            for chunk in chunking.recursive_split(text, doc_id, chunk_size=size, overlap=int(size * overlap_ratio))
        ]
        chunk_vectors = embed([chunk.text for chunk in chunks])
        query_vectors = embed([query for query, _, _ in qa_pairs])
        precisions, hits = [], []
        for (query, doc_id, answer), q_vec in zip(qa_pairs, query_vectors):
            ranked = sorted(zip(chunks, chunk_vectors), key=lambda pair: _cosine(q_vec, pair[1]), reverse=True)
            retrieved = [chunk for chunk, _ in ranked]
            precisions.append(precision_at_k(retrieved, doc_id))
            hits.append(answer_hit_at_k(retrieved, answer))
        report.append(
            {
                "chunk_size": size,
                "num_chunks": len(chunks),
                "precision_at_3": round(sum(precisions) / len(precisions), 3),
                "answer_hit_at_3": round(sum(hits) / len(hits), 3),
            }
        )
    return report


def bag_of_words_embedder(texts: list[str]) -> list[list[float]]:
    """Deterministic mock embedding: word counts over a shared vocabulary (no API calls)."""
    tokenized = [re.findall(r"[a-z0-9]+", text.lower()) for text in texts]
    vocabulary = sorted({word for words in CORPUS.values() for word in re.findall(r"[a-z0-9]+", words.lower())})
    index = {word: i for i, word in enumerate(vocabulary)}
    vectors = []
    for words in tokenized:
        vector = [0.0] * len(vocabulary)
        for word, count in Counter(words).items():
            if word in index and len(word) > 2:
                vector[index[word]] = float(count)
        vectors.append(vector)
    return vectors


# Exercise 4: query expansion + reciprocal rank fusion
def reciprocal_rank_fusion(ranked_lists: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, item_id in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def expanded_retrieve(
    query: str,
    paraphrase: Callable[[str], list[str]],
    search: Callable[[str], list[str]],
    top_k: int = 3,
) -> dict[str, Any]:
    """Generate 3 paraphrases, search with all 4 queries, and merge results with RRF."""
    variants = paraphrase(query)
    if len(variants) != 3:
        raise ValueError("The paraphraser must return exactly 3 paraphrases")
    queries = [query, *variants]
    fused = reciprocal_rank_fusion([search(q) for q in queries])
    return {"queries": queries, "results": fused[:top_k]}


def run_local_tests() -> None:
    print("Exercise 1: ingestion CLI (mock indexer)")
    with tempfile.TemporaryDirectory() as directory:
        docs = Path(directory)
        (docs / "rag.txt").write_text(CORPUS["rag"], encoding="utf-8")
        (docs / "notes.md").write_text("# Notes\n\n" + CORPUS["chunking"], encoding="utf-8")
        (docs / "ignore.pdf").write_text("not scanned", encoding="utf-8")
        indexed: list[tuple[str, int, dict]] = []
        report = ingest_directory(
            docs,
            index_chunks=lambda chunks, meta: indexed.append((chunks[0].doc_id, len(chunks), meta)),
            chunk_strategy="recursive",
            chunk_size=200,
            overlap=30,
        )
        assert set(report) == {"rag.txt", "notes.md"} and all(count > 1 for count in report.values())
        for doc_id, count, meta in indexed:
            print(f"  {doc_id}: {count} chunks, metadata={meta}")
    args = build_ingest_parser().parse_args(["--input-dir", "docs", "--chunk-size", "400", "--overlap", "50"])
    assert (args.chunk_strategy, args.chunk_size, args.overlap) == ("recursive", 400, 50)

    print("\nExercise 2: ChunkQualityScorer")
    scorer = ChunkQualityScorer(threshold=0.6)
    samples = [
        Chunk(CORPUS["embeddings"][:300].rsplit(". ", 1)[0] + ".", "good", 0, 0, 0),
        Chunk("the the the the the the the the", "repetitive", 1, 0, 0),
        Chunk("Fine-tuning updates the weights of a pretrained model using task-spe", "cut", 2, 0, 0),
    ]
    kept, reports = scorer.filter(samples)
    for quality in reports:
        print(
            f"  {quality.chunk.doc_id:<10} avg_len={quality.avg_sentence_length:<6} "
            f"richness={quality.vocabulary_richness:<6} mid_sentence={quality.ends_mid_sentence!s:<5} "
            f"score={quality.score}"
        )
    assert [chunk.doc_id for chunk in kept] == ["good"]
    print(f"  Kept: {[chunk.doc_id for chunk in kept]}")

    print("\nExercise 3: chunk-size comparison (bag-of-words mock embeddings)")
    comparison = evaluate_chunk_sizes(bag_of_words_embedder)
    for row in comparison:
        print(f"  size={row['chunk_size']:<5} chunks={row['num_chunks']:<3} Precision@3={row['precision_at_3']:<6} AnswerHit@3={row['answer_hit_at_3']}")
    assert [row["chunk_size"] for row in comparison] == [256, 512, 1024]

    print("\nExercise 4: query expansion + reciprocal rank fusion")
    fake_index = {
        "how does rag work": ["rag_0", "chunking_0", "embeddings_0"],
        "explain retrieval augmented generation": ["rag_0", "rag_1", "vectordb_0"],
        "what is rag": ["rag_1", "rag_0", "finetuning_0"],
        "rag architecture": ["rag_1", "vectordb_0", "rag_0"],
    }
    result = expanded_retrieve(
        "how does rag work",
        paraphrase=lambda _q: ["explain retrieval augmented generation", "what is rag", "rag architecture"],
        search=lambda q: fake_index[q],
    )
    print(f"  Queries: {result['queries']}")
    print(f"  Fused:   {[(doc, round(score, 4)) for doc, score in result['results']]}")
    assert result["results"][0][0] == "rag_0"


def run_api_exercises() -> None:
    import os

    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    indexing = load_section("Module 15/15.3/rag-indexer.py")
    client = OpenAI(api_key=os.environ["OPEN_ROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")
    model = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning:free")

    print("\nExercise 1 (live): ingest a temporary docs folder into ChromaDB")
    with tempfile.TemporaryDirectory() as directory:
        for doc_id, text in CORPUS.items():
            Path(directory, f"{doc_id}.txt").write_text(text, encoding="utf-8")
        run_ingest_cli(["--input-dir", directory, "--chunk-size", "400", "--overlap", "50", "--collection", "m15_ingest"])

    print("\nExercise 3 (live): chunk-size comparison with text-embedding-3-small")
    for row in evaluate_chunk_sizes(indexing.embed_texts):
        print(f"  size={row['chunk_size']:<5} chunks={row['num_chunks']:<3} Precision@3={row['precision_at_3']:<6} AnswerHit@3={row['answer_hit_at_3']}")

    print("\nExercise 4 (live): LLM paraphrases + RRF over the real index")
    chunks = [
        chunk
        for doc_id, text in CORPUS.items()
        for chunk in chunking.recursive_split(text, doc_id, chunk_size=256, overlap=30)
    ]
    vectors = indexing.embed_texts([chunk.text for chunk in chunks])

    def search(query: str) -> list[str]:
        q_vec = indexing.embed_texts([query])[0]
        ranked = sorted(zip(chunks, vectors), key=lambda pair: _cosine(q_vec, pair[1]), reverse=True)
        return [f"{chunk.doc_id}_{chunk.chunk_index}" for chunk, _ in ranked[:5]]

    def paraphrase(query: str) -> list[str]:
        response = client.chat.completions.create(
            model=model,
            max_tokens=256,
            temperature=0.7,
            response_format={"type": "json_object"},
            extra_body={"reasoning": {"enabled": False}},
            messages=[
                {"role": "system", "content": 'Return JSON: {"paraphrases": [three semantically different rewrites]}'},
                {"role": "user", "content": query},
            ],
        )
        return json.loads(response.choices[0].message.content)["paraphrases"][:3]

    result = expanded_retrieve("Why might my RAG system return outdated answers?", paraphrase, search)
    for query in result["queries"]:
        print(f"  query: {query}")
    by_id = {f"{chunk.doc_id}_{chunk.chunk_index}": chunk.text for chunk in chunks}
    for chunk_id, score in result["results"]:
        print(f"  {score:.4f} {chunk_id}: {by_id[chunk_id][:90]}...")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "ingest":
        run_ingest_cli(sys.argv[2:])
        raise SystemExit
    parser = argparse.ArgumentParser(description="Module 15 exercises")
    parser.add_argument(
        "--run-api-exercises",
        action="store_true",
        help="Run the exercises against real embeddings and the LLM via OpenRouter (uses API quota).",
    )
    arguments = parser.parse_args()
    run_local_tests()
    print("\nLocal Module 15 exercise tests passed.")
    if arguments.run_api_exercises:
        run_api_exercises()
    else:
        print("Use --run-api-exercises to run the exercises against the real API.")
