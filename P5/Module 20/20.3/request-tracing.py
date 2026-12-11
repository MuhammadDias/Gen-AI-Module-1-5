import time, uuid, json, logging
from dataclasses import dataclass, field
from contextlib import contextmanager
from typing import Optional, Any

log = logging.getLogger("tracer")


@dataclass
class Span:
    name:       str
    trace_id:   str
    span_id:    str             = field(default_factory=lambda: str(uuid.uuid4())[:8])
    parent_id:  Optional[str]  = None
    start_time: float           = field(default_factory=time.perf_counter)
    end_time:   Optional[float] = None
    attributes: dict            = field(default_factory=dict)
    events:     list[dict]      = field(default_factory=list)
    status:     str             = "ok"   # "ok" | "error"

    @property
    def duration_ms(self) -> float:
        if self.end_time is None:
            return 0.0
        return round((self.end_time - self.start_time) * 1000, 2)

    def set(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def event(self, name: str, **attrs) -> None:
        self.events.append({"name": name, "ts": time.perf_counter(), **attrs})

    def to_dict(self) -> dict:
        return {
            "trace_id":    self.trace_id,
            "span_id":     self.span_id,
            "name":        self.name,
            "duration_ms": self.duration_ms,
            "status":      self.status,
            "attributes":  self.attributes,
            "events":      self.events,
        }


class Tracer:
    def __init__(self):
        self._spans: list[Span] = []

    @contextmanager
    def span(self, name: str, trace_id: Optional[str] = None, parent_id: Optional[str] = None, **attrs):
        tid  = trace_id or str(uuid.uuid4())[:8]
        span = Span(name=name, trace_id=tid, parent_id=parent_id, attributes=dict(attrs))
        try:
            yield span
        except Exception as e:
            span.status = "error"
            span.set("error.message", str(e))
            raise
        finally:
            span.end_time = time.perf_counter()
            self._spans.append(span)
            # Book: extra=span.to_dict() -> KeyError, because "name" is a reserved LogRecord attribute
            log.info("Span completed", extra={"span": span.to_dict()})

    def get_trace(self, trace_id: str) -> list[Span]:
        return [s for s in self._spans if s.trace_id == trace_id]


tracer = Tracer()   # module-level singleton


# Usage in a RAG request:
def traced_rag_query(question: str, retriever, generator) -> dict:
    tid = str(uuid.uuid4())[:8]
    with tracer.span("rag_request", trace_id=tid, question=question[:80]) as root:
        with tracer.span("retrieve", trace_id=tid, parent_id=root.span_id) as ret:
            chunks = retriever.retrieve(question, k=5)
            ret.set("chunks_returned", len(chunks))
            ret.set("top_score", chunks[0].score if chunks else 0)
        with tracer.span("generate", trace_id=tid, parent_id=root.span_id) as gen:
            answer = generator(question, chunks)
            gen.set("answer_chars", len(answer))
        root.set("total_chunks", len(chunks))
        return {"answer": answer, "trace_id": tid}


if __name__ == "__main__":
    import importlib.util
    import os
    import sys
    from pathlib import Path

    from dotenv import load_dotenv
    from openai import OpenAI

    def load_section(relative_path: str):
        path = Path(__file__).resolve().parents[2] / relative_path
        name = "p5_" + "".join(ch if ch.isalnum() else "_" for ch in relative_path)
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        return sys.modules[name]

    load_section("Module 20/20.2/structured-logging.py").configure_logging("INFO")
    for noisy in ("httpx", "httpx2", "openai", "chromadb"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # Real retriever from Module 15 (15.3 indexer + 15.4 retriever, OpenRouter embeddings)
    retriever_mod = load_section("../P4/Module 15/15.4/rag-retriever.py")
    chunking = load_section("../P4/Module 15/15.2/chunking-strategies.py")
    indexer = retriever_mod.indexing.RAGIndexer("tracing_demo")
    indexer.index_chunks(chunking.sentence_chunk(
        "RAG retrieves relevant chunks from a vector store and passes them to the LLM as context. "
        "Tracing shows how long retrieval, reranking and generation take for each request. "
        "Spans share a trace_id and point to their parent span.",
        "tracing_doc", sentences_per_chunk=1, overlap_sentences=0,
    ))
    retriever = retriever_mod.RAGRetriever(indexer._collection)

    load_dotenv()
    llm = OpenAI(api_key=os.environ["OPEN_ROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")

    def generator(question: str, chunks) -> str:
        context = "\n\n".join(c.text for c in chunks)
        try:
            response = llm.chat.completions.create(
                model=os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning:free"),
                max_tokens=200,
                extra_body={"reasoning": {"enabled": False}},
                messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\nAnswer in one sentence."}],
            )
            return response.choices[0].message.content or ""
        except Exception as error:  # e.g. 429 when the free daily quota is used up
            return f"(generation failed: {type(error).__name__})"

    result = traced_rag_query("What does tracing show in a RAG system?", retriever, generator)
    print("\nAnswer:", result["answer"])
    print("Spans in trace", result["trace_id"])
    for span in tracer.get_trace(result["trace_id"]):
        print(f"  {span.name:<12} parent={span.parent_id or '-':<8} {span.duration_ms:>8} ms  {span.attributes}")
