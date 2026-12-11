import json, time
import importlib.util
import sys
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Callable


def load_section(relative_path: str):
    """Load an earlier section file (folder/file names contain spaces and hyphens)."""
    path = Path(__file__).resolve().parents[2] / relative_path
    name = "p5_" + "".join(ch if ch.isalnum() else "_" for ch in relative_path)
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


judge_module = load_section("Module 20/20.4/llm-as-judge.py")
RAGEvalCase = judge_module.RAGEvalCase
run_eval_suite = judge_module.run_eval_suite


@dataclass
class RegressionTestCase:
    id:           str
    input:        dict           # request payload
    expected:     dict           # expected keys/values in response
    eval_fns:     list[str]      # names of eval functions to run


class RegressionSuite:
    """
    Run a fixed set of test cases against the current app.
    Compare scores to a baseline to detect regressions.
    """

    def __init__(self, baseline_path: str = "baselines/eval_baseline.json"):
        self.baseline_path = Path(baseline_path)
        self._baseline     = self._load_baseline()

    def _load_baseline(self) -> dict:
        if self.baseline_path.exists():
            return json.loads(self.baseline_path.read_text())
        return {}

    def save_baseline(self, results: dict) -> None:
        self.baseline_path.parent.mkdir(parents=True, exist_ok=True)
        self.baseline_path.write_text(json.dumps(results, indent=2))
        print(f"Baseline saved to {self.baseline_path}")

    def compare_to_baseline(self, current: dict, threshold: float = 0.05) -> list[dict]:
        """
        Flag any metric that dropped by more than `threshold` vs baseline.
        Returns list of regressions.
        """
        regressions = []
        for metric, current_score in current.get("summary", {}).items():
            if metric == "n":
                continue
            baseline_score = self._baseline.get("summary", {}).get(metric)
            if baseline_score is None:
                continue
            drop = baseline_score - current_score
            if drop > threshold:
                regressions.append({
                    "metric":    metric,
                    "baseline":  baseline_score,
                    "current":   current_score,
                    "drop":      round(drop, 4),
                })
        return regressions


def run_regression_check(
    pipeline_fn: Callable[[str], dict],
    test_cases:  list[dict],
    suite:       RegressionSuite,
) -> bool:
    """
    Returns True if no regressions detected.
    Each test_case: {"question": str, "context": str, "ground_truth": str}
    """
    eval_cases = []
    for tc in test_cases:
        result  = pipeline_fn(tc["question"])
        context = "\n\n".join(s["text"] for s in result.get("sources", []))
        eval_cases.append(RAGEvalCase(
            question=tc["question"],
            context=context or tc.get("context", ""),
            answer=result.get("answer", ""),
            ground_truth=tc["ground_truth"],
        ))
    current_results = run_eval_suite(eval_cases)
    regressions     = suite.compare_to_baseline(current_results)
    if regressions:
        print("REGRESSIONS DETECTED:")
        for r in regressions:
            print(f"  {r['metric']}: {r['baseline']:.3f} → {r['current']:.3f} (drop: {r['drop']:.3f})")
        return False
    print(f"No regressions. Scores: {current_results['summary']}")
    return True


if __name__ == "__main__":
    import argparse
    import tempfile

    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-api", action="store_true", help="Also run run_regression_check with the LLM judge.")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        # 1) Baseline comparison (no API calls)
        suite = RegressionSuite(str(Path(tmp) / "baselines" / "eval_baseline.json"))
        suite.save_baseline({"summary": {"faithfulness": 0.90, "answer_relevance": 0.88, "hallucination": 0.95, "n": 3}})
        suite = RegressionSuite(str(Path(tmp) / "baselines" / "eval_baseline.json"))  # reload from disk
        current = {"summary": {"faithfulness": 0.78, "answer_relevance": 0.87, "hallucination": 0.96, "n": 3}}
        print("Regressions vs baseline:", suite.compare_to_baseline(current))

        # 2) Full regression check (LLM judge)
        if args.run_api:
            docs = {
                "What is RAG?": "RAG retrieves documents at inference time and adds them to the prompt.",
                "What does ChromaDB store?": "ChromaDB stores embeddings and metadata for similarity search.",
            }

            def pipeline_fn(question: str) -> dict:  # stand-in for the real RAG pipeline
                return {"answer": docs[question], "sources": [{"text": docs[question]}]}

            cases = [{"question": q, "context": c, "ground_truth": c} for q, c in docs.items()]
            print("\nPipeline v1:")
            passed = run_regression_check(pipeline_fn, cases, suite)
            print("passed:", passed)
        else:
            print("Use --run-api to run run_regression_check with the LLM judge.")
