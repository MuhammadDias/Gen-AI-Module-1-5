"""20.1 Why Observability Matters - the three pillars plus evaluation on top."""
import sys

sys.stdout.reconfigure(encoding="utf-8")

PILLARS = {
    "Logs": "structured records of every event (requests, errors, LLM calls, retrieval results)",
    "Traces": "end-to-end timing across all steps of a single request (retrieval → rerank → generate)",
    "Metrics": "aggregated measurements over time (P95 latency, token cost per day, RAG precision)",
}

EVALUATION = "uses the logged inputs/outputs to compute quality scores that drive iteration"

if __name__ == "__main__":
    print("A production GenAI system without observability is a black box.")
    print("You cannot improve what you cannot measure.\n")
    for name, description in PILLARS.items():
        print(f"  {name:<8} - {description}")
    print(f"\n  Evaluation sits on top of these: it {EVALUATION}.")
    print("""
        ┌──────────────────────────────┐
        │  Evaluation (quality scores) │
        └──────────────┬───────────────┘
     ┌─────────────────┼─────────────────┐
   Logs              Traces            Metrics
 (20.2 JSON)     (20.3 spans)    (20.6 dashboard)""")
