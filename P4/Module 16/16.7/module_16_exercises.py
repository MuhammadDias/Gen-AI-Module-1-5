from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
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


m15 = load_section("Module 15/15.8/module_15_exercises.py")  # CORPUS, QA_PAIRS, bag-of-words embedder
chunking = load_section("Module 15/15.2/chunking-strategies.py")
rrf_module = load_section("Module 16/16.3/reciprocal-rank-fusion.py")
bm25_module = load_section("Module 16/16.4/hybrid-search.py")
RankedResult = rrf_module.RankedResult

CHUNKS = [
    chunk
    for doc_id, text in m15.CORPUS.items()
    for chunk in chunking.recursive_split(text, doc_id, chunk_size=256, overlap=30)
]
CHUNK_BY_ID = {f"{chunk.doc_id}_{chunk.chunk_index}": chunk for chunk in CHUNKS}

# Query type labels used to answer "which query types benefit most from HyDE?"
QUERY_TYPES = [
    "conceptual", "conceptual", "keyword", "numeric", "numeric",
    "conceptual", "keyword", "keyword", "numeric", "conceptual",
]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def doc_precision_at_3(chunk_ids: Sequence[str], doc_id: str) -> float:
    return sum(1 for cid in chunk_ids[:3] if CHUNK_BY_ID[cid].doc_id == doc_id) / 3


class DenseIndex:
    """In-memory dense index over CHUNKS for a given embedding function."""

    def __init__(self, embed: Callable[[list[str]], list[list[float]]]) -> None:
        self.embed = embed
        self.ids = list(CHUNK_BY_ID)
        self.vectors = embed([CHUNK_BY_ID[cid].text for cid in self.ids])

    def search_vector(self, vector: Sequence[float], k: int = 5) -> list[str]:
        ranked = sorted(zip(self.ids, self.vectors), key=lambda pair: cosine(vector, pair[1]), reverse=True)
        return [cid for cid, _ in ranked[:k]]

    def search(self, text: str, k: int = 5) -> list[str]:
        return self.search_vector(self.embed([text])[0], k)


def bm25_search(query: str, k: int = 5) -> list[str]:
    from rank_bm25 import BM25Okapi

    ids = list(CHUNK_BY_ID)
    bm25 = BM25Okapi([bm25_module.tokenize(CHUNK_BY_ID[cid].text) for cid in ids])
    scores = bm25.get_scores(bm25_module.tokenize(query))
    return [cid for cid, _ in sorted(zip(ids, scores), key=lambda pair: pair[1], reverse=True)[:k]]


# Exercise 1: HyDE vs direct retrieval, Precision@3 on 10 test queries
def compare_hyde(
    direct_search: Callable[[str], list[str]],
    hyde_search: Callable[[str], list[str]],
    qa_pairs: Sequence[tuple[str, str, str]] = m15.QA_PAIRS,
    query_types: Sequence[str] = QUERY_TYPES,
) -> dict[str, Any]:
    rows = []
    for (query, doc_id, _), query_type in zip(qa_pairs, query_types):
        rows.append(
            {
                "query": query,
                "type": query_type,
                "direct": doc_precision_at_3(direct_search(query), doc_id),
                "hyde": doc_precision_at_3(hyde_search(query), doc_id),
            }
        )
    by_type: dict[str, list[float]] = {}
    for row in rows:
        by_type.setdefault(row["type"], []).append(row["hyde"] - row["direct"])
    gains = {query_type: round(sum(v) / len(v), 3) for query_type, v in by_type.items()}
    return {
        "rows": rows,
        "direct_mean": round(sum(r["direct"] for r in rows) / len(rows), 3),
        "hyde_mean": round(sum(r["hyde"] for r in rows) / len(rows), 3),
        "gain_by_type": gains,
        "best_type": max(gains, key=gains.get),
    }


# Exercise 2: self-query system with 5 metadata fields and 15 test queries
SELF_QUERY_FIELDS = {
    "category": "Document category: tutorial, reference, case_study, benchmark",
    "year": "Publication year as integer (e.g. 2024)",
    "language": "Programming language: python, javascript, rust, go",
    "difficulty": "Content difficulty: beginner, intermediate, advanced",
    "author": "Author name in lowercase, e.g. alice, bob, carol",
}

SELF_QUERY_CASES: list[tuple[str, dict[str, Any]]] = [
    ("Python tutorials about RAG", {"language": "python", "category": "tutorial"}),
    ("Rust benchmarks for vector search", {"language": "rust", "category": "benchmark"}),
    ("Beginner guides to embeddings", {"difficulty": "beginner"}),
    ("Advanced case studies on chunking", {"difficulty": "advanced", "category": "case_study"}),
    ("Articles about reranking written by alice", {"author": "alice"}),
    ("JavaScript reference docs for LangChain", {"language": "javascript", "category": "reference"}),
    ("Intermediate Go tutorials on HNSW", {"language": "go", "difficulty": "intermediate", "category": "tutorial"}),
    ("Benchmarks by carol about hybrid search", {"author": "carol", "category": "benchmark"}),
    ("Beginner python reference on tokenizers", {"difficulty": "beginner", "language": "python", "category": "reference"}),
    ("Case studies from bob on RAG evaluation", {"author": "bob", "category": "case_study"}),
    ("Advanced rust tutorials on memory systems", {"difficulty": "advanced", "language": "rust", "category": "tutorial"}),
    ("Reference material on HyDE by alice", {"author": "alice", "category": "reference"}),
    ("Beginner javascript case studies about chatbots", {"difficulty": "beginner", "language": "javascript", "category": "case_study"}),
    ("Intermediate benchmarks of embedding models", {"difficulty": "intermediate", "category": "benchmark"}),
    ("Go reference by bob on vector databases", {"language": "go", "author": "bob", "category": "reference"}),
]


def filters_to_dict(filters: Sequence[Any]) -> dict[str, Any]:
    """Keep only equality filters, normalised to lowercase strings."""
    result = {}
    for f in filters:
        if f.operator == "eq":
            result[f.field] = str(f.value).lower()
    return result


def verify_self_query(parse: Callable[[str], Any], cases=SELF_QUERY_CASES) -> list[dict[str, Any]]:
    report = []
    for query, expected in cases:
        parsed = parse(query)
        extracted = filters_to_dict(parsed.filters)
        missing = {k: v for k, v in expected.items() if extracted.get(k) != v}
        extra = {k: v for k, v in extracted.items() if k not in expected}
        report.append(
            {"query": query, "semantic": parsed.semantic_query, "extracted": extracted,
             "missing": missing, "extra": extra, "correct": not missing}
        )
    return report


# Exercise 3: RRF over BM25 + dense + HyDE vs each method alone
def compare_fusion(
    methods: dict[str, Callable[[str], list[str]]],
    qa_pairs: Sequence[tuple[str, str, str]] = m15.QA_PAIRS,
) -> dict[str, float]:
    totals = {name: 0.0 for name in [*methods, "rrf"]}
    for query, doc_id, _ in qa_pairs:
        rankings = {name: search(query) for name, search in methods.items()}
        for name, ranking in rankings.items():
            totals[name] += doc_precision_at_3(ranking, doc_id)
        fused = rrf_module.reciprocal_rank_fusion(
            [[RankedResult(cid, CHUNK_BY_ID[cid].text, 0.0) for cid in ranking] for ranking in rankings.values()],
            top_n=3,
        )
        totals["rrf"] += doc_precision_at_3([r.id for r in fused], doc_id)
    return {name: round(total / len(qa_pairs), 3) for name, total in totals.items()}


# Exercise 4: RAGEvalDashboard - 20 cases, CSV export, report table
EVAL_CASES = [
    {"question": q, "ground_truth": gt}
    for q, gt in [
        ("What does the retriever do in RAG?", "It searches a knowledge base for passages related to the question."),
        ("Why does a RAG index go stale?", "It has not been refreshed after documents change."),
        ("Why do teams add reranking?", "To improve precision."),
        ("Can RAG answer about private data without retraining?", "Yes, documents are fetched at inference time."),
        ("Which chunking method may cut sentences in half?", "Fixed-size chunking."),
        ("What order does recursive splitting try?", "Paragraphs first, then sentences, then words."),
        ("How much overlap should chunks have?", "Ten to fifteen percent."),
        ("What chunk size suits technical documentation?", "Four hundred to six hundred characters."),
        ("What is an embedding?", "A vector of numbers that captures the meaning of text."),
        ("What does cosine similarity ignore?", "The length of the vectors."),
        ("How many dimensions does text-embedding-3-small return?", "1536 dimensions."),
        ("Why embed queries with the same model as documents?", "So both live in the same vector space."),
        ("Where does ChromaDB persist collections?", "To local disk."),
        ("What is Pinecone?", "A managed cloud vector database service that scales to billions of vectors."),
        ("Which vector database supports hybrid search?", "Weaviate."),
        ("What index do most vector databases use?", "HNSW for approximate nearest-neighbour search."),
        ("What does LoRA train?", "Small low-rank adapter matrices instead of every weight."),
        ("How big is a LoRA adapter?", "Only a few megabytes."),
        ("Is fine-tuning good for adding fresh facts?", "No, it is a poor way to add fresh facts."),
        ("What matters more than the number of epochs?", "Training data quality."),
    ]
]


@dataclass
class EvalRow:
    question: str
    answer: str
    faithfulness: float
    answer_relevance: float
    context_recall: float


class RAGEvalDashboard:
    METRICS = ("faithfulness", "answer_relevance", "context_recall")

    def __init__(
        self,
        answer: Callable[[str], tuple[str, str]],
        faithfulness: Callable[[str, str], float],
        relevance: Callable[[str, str], float],
        recall: Callable[[str, str], float],
    ) -> None:
        self.answer = answer  # question -> (answer, retrieved context text)
        self.faithfulness = faithfulness
        self.relevance = relevance
        self.recall = recall
        self.rows: list[EvalRow] = []

    def run(self, cases: Sequence[dict[str, str]] = EVAL_CASES) -> list[EvalRow]:
        self.rows = []
        for case in cases:
            answer, context = self.answer(case["question"])
            self.rows.append(
                EvalRow(
                    question=case["question"],
                    answer=answer,
                    faithfulness=self.faithfulness(answer, context),
                    answer_relevance=self.relevance(case["question"], answer),
                    context_recall=self.recall(context, case["ground_truth"]),
                )
            )
        return self.rows

    def save_csv(self, path: str | Path) -> Path:
        path = Path(path)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(EvalRow.__dataclass_fields__))
            writer.writeheader()
            writer.writerows(asdict(row) for row in self.rows)
        return path

    def report(self) -> str:
        lines = [f"{'#':>2}  {'Question':<52}{'Faith':>7}{'Relev':>7}{'Recall':>7}", "-" * 75]
        for i, row in enumerate(self.rows, start=1):
            lines.append(
                f"{i:>2}  {row.question[:50]:<52}{row.faithfulness:>7.2f}"
                f"{row.answer_relevance:>7.2f}{row.context_recall:>7.2f}"
            )
        lines += ["-" * 75, f"{'Metric':<22}{'Mean':>8}{'Min':>8}{'Max':>8}"]
        for metric in self.METRICS:
            scores = [getattr(row, metric) for row in self.rows]
            lines.append(f"{metric:<22}{sum(scores)/len(scores):>8.3f}{min(scores):>8.3f}{max(scores):>8.3f}")
        return "\n".join(lines)


def run_local_tests() -> None:
    index = DenseIndex(m15.bag_of_words_embedder)

    print("Exercise 1: HyDE vs direct (mock HyDE expands the query with its source document text)")
    expected_doc = {query: doc_id for query, doc_id, _ in m15.QA_PAIRS}
    comparison = compare_hyde(index.search, lambda q: index.search(q + " " + m15.CORPUS[expected_doc[q]][:200]))
    for row in comparison["rows"]:
        print(f"  [{row['type']:<10}] direct={row['direct']:.2f} hyde={row['hyde']:.2f}  {row['query']}")
    print(f"  Mean P@3: direct={comparison['direct_mean']} hyde={comparison['hyde_mean']}")
    print(f"  Gain by query type: {comparison['gain_by_type']} -> best: {comparison['best_type']}")
    assert comparison["hyde_mean"] >= comparison["direct_mean"]

    print("\nExercise 2: self-query verification (mock parser)")
    from pydantic import BaseModel

    class F(BaseModel):
        field: str
        operator: str
        value: Any

    class P(BaseModel):
        semantic_query: str
        filters: list[F]

    expected_by_query = dict(SELF_QUERY_CASES)

    def mock_parse(query: str) -> P:
        filters = [F(field=k, operator="eq", value=v) for k, v in expected_by_query[query].items()]
        if query.startswith("Rust"):
            filters = filters[:1]  # simulate a missed filter
        return P(semantic_query=query, filters=filters)

    report = verify_self_query(mock_parse)
    correct = sum(row["correct"] for row in report)
    print(f"  {correct}/{len(report)} correct; first miss: {next(r for r in report if not r['correct'])['missing']}")
    assert len(SELF_QUERY_CASES) == 15 and len(SELF_QUERY_FIELDS) == 5 and correct == 14

    print("\nExercise 3: RRF vs individual methods (BM25 + mock dense + mock HyDE)")
    scores = compare_fusion(
        {
            "bm25": bm25_search,
            "dense": index.search,
            "hyde": lambda q: index.search(q + " " + m15.CORPUS[expected_doc[q]][:200]),
        }
    )
    print(f"  Precision@3: {scores}")
    assert set(scores) == {"bm25", "dense", "hyde", "rrf"}

    print("\nExercise 4: RAGEvalDashboard (mock scorers)")
    dashboard = RAGEvalDashboard(
        answer=lambda q: (f"Answer to {q}", "context"),
        faithfulness=lambda a, c: 0.9,
        relevance=lambda q, a: 0.8,
        recall=lambda c, gt: 0.7,
    )
    dashboard.run()
    with tempfile.TemporaryDirectory() as directory:
        path = dashboard.save_csv(Path(directory) / "eval.csv")
        with path.open(encoding="utf-8") as handle:
            assert len(list(csv.DictReader(handle))) == 20
    print("\n".join(dashboard.report().splitlines()[-5:]))
    assert len(EVAL_CASES) == 20


def run_api_exercises() -> None:
    indexing = load_section("Module 15/15.3/rag-indexer.py")
    hyde = load_section("Module 16/16.1/hyde.py")
    self_query = load_section("Module 16/16.2/self-query-retrieval.py")
    evaluation = load_section("Module 16/16.6/rag-evaluation.py")
    pipeline_module = load_section("Module 15/15.7/rag-pipeline.py")

    index = DenseIndex(indexing.embed_texts)
    hypotheses: dict[str, str] = {}

    def hyde_search(query: str) -> list[str]:
        if query not in hypotheses:
            hypotheses[query] = hyde.generate_hypothetical_document(query)
        return index.search(hypotheses[query])

    print("\nExercise 1 (live): HyDE vs direct with text-embedding-3-small")
    comparison = compare_hyde(index.search, hyde_search)
    for row in comparison["rows"]:
        print(f"  [{row['type']:<10}] direct={row['direct']:.2f} hyde={row['hyde']:.2f}  {row['query']}")
    print(f"  Mean P@3: direct={comparison['direct_mean']} hyde={comparison['hyde_mean']}")
    print(f"  Gain by query type: {comparison['gain_by_type']} -> benefits most: {comparison['best_type']}")

    print("\nExercise 2 (live): self-query parsing of 15 queries")
    report = verify_self_query(lambda q: self_query.self_query_parse(q, SELF_QUERY_FIELDS))
    for row in report:
        mark = "OK " if row["correct"] else "MISS"
        print(f"  {mark} {row['query']:<50} -> {row['extracted']}" + (f" missing={row['missing']}" if row["missing"] else ""))
    print(f"  Correct: {sum(r['correct'] for r in report)}/{len(report)}")

    print("\nExercise 3 (live): RRF vs BM25 / dense / HyDE")
    print(f"  Precision@3: {compare_fusion({'bm25': bm25_search, 'dense': index.search, 'hyde': hyde_search})}")

    print("\nExercise 4 (live): RAGEvalDashboard on 20 cases")
    retrieval = load_section("Module 15/15.4/rag-retriever.py")
    indexer = indexing.RAGIndexer("module16_dashboard")
    retriever = retrieval.RAGRetriever(indexer._collection)
    pipeline = pipeline_module.RAGPipeline(indexer, retriever, final_k=3)
    pipeline.add_documents(list(m15.CORPUS.values()), list(m15.CORPUS), chunk_size=256, overlap=30)

    def answer(question: str) -> tuple[str, str]:
        chunks = retriever.retrieve(question, k=3)
        system, user = pipeline.prompt_builder.build(question, chunks)
        response = pipeline_module.openai_client.chat.completions.create(
            model=pipeline_module.LLM_MODEL,
            max_tokens=512,
            extra_body={"reasoning": {"enabled": False}},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return response.choices[0].message.content, "\n\n".join(c.text for c in chunks)

    dashboard = RAGEvalDashboard(
        answer,
        evaluation.evaluate_faithfulness,
        evaluation.evaluate_answer_relevance,
        evaluation.evaluate_context_recall,
    )
    dashboard.run()
    csv_path = dashboard.save_csv(Path(__file__).with_name("rag_eval_results.csv"))
    print(dashboard.report())
    print(f"\nSaved per-question scores to {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Module 16 exercises")
    parser.add_argument(
        "--run-api-exercises",
        action="store_true",
        help="Run the exercises against real embeddings and the LLM via OpenRouter (uses API quota).",
    )
    arguments = parser.parse_args()
    run_local_tests()
    print("\nLocal Module 16 exercise tests passed.")
    if arguments.run_api_exercises:
        run_api_exercises()
    else:
        print("Use --run-api-exercises to run the exercises against the real API.")
