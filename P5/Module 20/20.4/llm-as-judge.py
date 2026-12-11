import os, json
from openai import OpenAI
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

# Book: OpenAI(api_key=os.environ["OPENAI_API_KEY"]) - judge calls go through OpenRouter here.
client = OpenAI(api_key=os.environ["OPEN_ROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")


@dataclass
class EvalScore:
    score:      float   # 0.0 – 1.0
    reasoning:  str
    passed:     bool


# Book: "gpt-4o" - use a strong judge, even if app uses a cheaper model (override with JUDGE_MODEL)
JUDGE_MODEL = os.getenv("JUDGE_MODEL", os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning:free"))


def judge(system: str, user: str) -> EvalScore:
    """Call the judge LLM and parse a structured score."""
    resp = client.chat.completions.create(
        model       = JUDGE_MODEL,
        max_tokens  = 256,
        temperature = 0,
        response_format={"type": "json_object"},
        extra_body  = {"reasoning": {"enabled": False}},  # reasoning models return empty JSON otherwise
        messages    = [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
    )
    data = json.loads(resp.choices[0].message.content)
    score = float(data.get("score", 0.0))
    return EvalScore(
        score=score,
        reasoning=data.get("reasoning", ""),
        passed=score >= 0.7,
    )


def eval_faithfulness(answer: str, context: str) -> EvalScore:
    """Every claim in the answer must be supported by the context."""
    return judge(
        system="""Score whether the answer is fully grounded in the context.
1.0 = every claim is supported. 0.0 = answer contradicts or ignores context.
Return JSON: {"score": float, "reasoning": "one sentence"}""",
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
    )


def eval_answer_relevance(question: str, answer: str) -> EvalScore:
    """The answer should directly and completely address the question."""
    return judge(
        system="""Score how well the answer addresses the question.
1.0 = completely and directly answers. 0.0 = irrelevant or evasive.
Return JSON: {"score": float, "reasoning": "one sentence"}""",
        user=f"Question: {question}\n\nAnswer: {answer}",
    )


def eval_hallucination(answer: str, context: str) -> EvalScore:
    """Detect whether the answer introduces facts not present in the context."""
    return judge(
        system="""Check whether the answer introduces facts NOT present in the context.
1.0 = no hallucination detected. 0.0 = clear hallucination found.
Return JSON: {"score": float, "reasoning": "one sentence", "hallucinated_claims": ["..."]}""",
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
    )


def eval_conciseness(question: str, answer: str, ideal_words: int = 100) -> EvalScore:
    """Penalise unnecessary verbosity."""
    word_count = len(answer.split())
    ratio      = min(ideal_words / max(word_count, 1), 1.0)
    # Blend length ratio with LLM score
    llm_score  = judge(
        system=f"""Score the answer's conciseness for the question.
Ideal length is around {ideal_words} words.
1.0 = perfectly concise. 0.0 = extremely verbose or padded.
Return JSON: {{"score": float, "reasoning": "one sentence"}}""",
        user=f"Question: {question}\n\nAnswer ({word_count} words): {answer}",
    )
    combined = 0.5 * llm_score.score + 0.5 * ratio
    return EvalScore(score=round(combined, 3), reasoning=llm_score.reasoning, passed=combined >= 0.7)


# ── Run a full eval suite ─────────────────────────────────────────────────
@dataclass
class RAGEvalCase:
    question:     str
    context:      str
    answer:       str
    ground_truth: str


def run_eval_suite(cases: list[RAGEvalCase]) -> dict:
    results = []
    for case in cases:
        result = {
            "question":         case.question,
            "faithfulness":     eval_faithfulness(case.answer, case.context).score,
            "answer_relevance": eval_answer_relevance(case.question, case.answer).score,
            "hallucination":    eval_hallucination(case.answer, case.context).score,
        }
        results.append(result)
    metrics = ["faithfulness", "answer_relevance", "hallucination"]
    summary = {
        m: round(sum(r[m] for r in results) / len(results), 4)
        for m in metrics
    }
    summary["n"] = len(results)
    return {"summary": summary, "results": results}


if __name__ == "__main__":
    context = "ChromaDB is an open-source vector database. It supports cosine, L2 and inner-product distance."
    good = "ChromaDB is an open-source vector database that supports cosine distance."
    bad = "ChromaDB is a paid graph database created by Google in 2010."
    question = "What is ChromaDB?"

    print(f"Judge model: {JUDGE_MODEL}\n")
    for label, answer in (("grounded", good), ("hallucinated", bad)):
        f = eval_faithfulness(answer, context)
        h = eval_hallucination(answer, context)
        print(f"[{label}] faithfulness={f.score:.2f} passed={f.passed} - {f.reasoning}")
        print(f"[{label}] hallucination={h.score:.2f} passed={h.passed} - {h.reasoning}")

    c = eval_conciseness(question, good, ideal_words=20)
    print(f"\nconciseness={c.score} passed={c.passed} - {c.reasoning}")

    suite = run_eval_suite([RAGEvalCase(question, context, good, "An open-source vector database.")])
    print("\nSuite summary:", suite["summary"])
