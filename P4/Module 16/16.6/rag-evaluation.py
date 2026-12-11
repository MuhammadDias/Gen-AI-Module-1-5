import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Book: OpenAI(api_key=OPENAI_API_KEY) + "gpt-4o-mini"; here an OpenRouter model is used.
client = OpenAI(
    api_key=os.environ["OPEN_ROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
)
LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning:free")
NO_REASONING = {"reasoning": {"enabled": False}}


@dataclass
class RAGEvalResult:
    question: str
    answer: str
    context: str
    ground_truth: str
    faithfulness: float  # 0-1: answer supported by context
    answer_relevance: float  # 0-1: answer addresses the question
    context_recall: float  # 0-1: context contains ground truth info


def evaluate_faithfulness(answer: str, context: str) -> float:
    """
    Score how faithfully the answer is grounded in the context.
    1.0 = every claim in the answer is supported by context
    0.0 = answer contains claims not in context
    """
    response = client.chat.completions.create(
        model=LLM_MODEL,
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        extra_body=NO_REASONING,
        messages=[
            {
                "role": "system",
                "content": """Score how faithfully the answer is grounded in the context.
Return JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}""",
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nAnswer:\n{answer}",
            },
        ],
    )
    data = json.loads(response.choices[0].message.content)
    return float(data.get("score", 0.0))


def evaluate_answer_relevance(question: str, answer: str) -> float:
    """Score how well the answer addresses the question."""
    response = client.chat.completions.create(
        model=LLM_MODEL,
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        extra_body=NO_REASONING,
        messages=[
            {
                "role": "system",
                "content": 'Score how well the answer addresses the question. Return JSON: {"score": <float 0-1>, "reason": "<one sentence>"}',
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nAnswer: {answer}",
            },
        ],
    )
    data = json.loads(response.choices[0].message.content)
    return float(data.get("score", 0.0))


def evaluate_context_recall(context: str, ground_truth: str) -> float:
    """Score whether the context contains the key information from ground truth."""
    response = client.chat.completions.create(
        model=LLM_MODEL,
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        extra_body=NO_REASONING,
        messages=[
            {
                "role": "system",
                "content": 'Score how much of the ground truth information is present in the context. Return JSON: {"score": <float 0-1>, "reason": "<one sentence>"}',
            },
            {
                "role": "user",
                "content": f"Ground truth: {ground_truth}\n\nContext: {context}",
            },
        ],
    )
    data = json.loads(response.choices[0].message.content)
    return float(data.get("score", 0.0))


def run_rag_eval(test_cases: list[dict], pipeline: "RAGPipeline") -> list[RAGEvalResult]:
    """
    Run evaluation across a test set.
    Each test case: {"question": str, "ground_truth": str}
    """
    results = []
    for case in test_cases:
        output = pipeline.query(case["question"])
        context = "\n\n".join(c["doc_id"] for c in output["sources"])  # simplified

        faithfulness = evaluate_faithfulness(output["answer"], context)
        answer_relevance = evaluate_answer_relevance(case["question"], output["answer"])
        context_recall = evaluate_context_recall(context, case["ground_truth"])

        results.append(RAGEvalResult(
            question=case["question"],
            answer=output["answer"],
            context=context,
            ground_truth=case["ground_truth"],
            faithfulness=faithfulness,
            answer_relevance=answer_relevance,
            context_recall=context_recall,
        ))
    return results


def print_eval_report(results: list[RAGEvalResult]) -> None:
    print(f"{'Metric':<22}{'Mean':>8}{'Min':>8}{'Max':>8}")
    print("-" * 50)
    for metric in ["faithfulness", "answer_relevance", "context_recall"]:
        scores = [getattr(r, metric) for r in results]
        print(f"{metric:<22}{sum(scores)/len(scores):>8.3f}{min(scores):>8.3f}{max(scores):>8.3f}")
    print(f"\nTotal evaluated: {len(results)} questions")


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


if __name__ == "__main__":
    indexing = load_section("Module 15/15.3/rag-indexer.py")
    retrieval = load_section("Module 15/15.4/rag-retriever.py")
    pipeline_module = load_section("Module 15/15.7/rag-pipeline.py")

    indexer = indexing.RAGIndexer("module16_eval_demo")
    pipeline = pipeline_module.RAGPipeline(indexer, retrieval.RAGRetriever(indexer._collection), final_k=2)
    pipeline.add_documents(
        texts=[
            "RAG retrieves relevant documents at inference time and injects them into the prompt.",
            "Chunk overlap of 10-15% preserves context across chunk boundaries.",
        ],
        doc_ids=["rag_intro", "chunk_overlap"],
    )
    test_cases = [
        {"question": "What does RAG do at inference time?",
         "ground_truth": "It retrieves relevant documents and injects them into the prompt."},
        {"question": "How much chunk overlap is recommended?",
         "ground_truth": "An overlap of 10-15% of the chunk size."},
    ]
    results = run_rag_eval(test_cases, pipeline)
    for result in results:
        print(f"Q: {result.question}\nA: {result.answer}\n")
    print_eval_report(results)
