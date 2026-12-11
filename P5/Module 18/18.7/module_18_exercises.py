"""Module 18 exercises.

python module_18_exercises.py            -> run local tests (no API calls)
streamlit run module_18_exercises.py     -> open the four exercise apps (uses the API)
"""
from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import json
import os
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field

LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning:free")
VISION_MODEL = os.getenv("VISION_MODEL", "nvidia/nemotron-3.5-super-vl:free")  # book: Claude (vision)
COMPARE_MODELS = [LLM_MODEL, "google/gemma-4-31b-it:free"]
NO_REASONING = {"reasoning": {"enabled": False}}


# Exercise 1: model comparison - two models at once via asyncio.gather in a worker thread
@dataclass
class ModelResult:
    model: str
    text: str
    latency_s: float
    input_tokens: int
    output_tokens: int
    error: str = ""


async def call_model_async(async_client, model: str, prompt: str) -> ModelResult:
    started = time.perf_counter()
    try:
        response = await async_client.chat.completions.create(
            model=model,
            max_tokens=512,
            extra_body=NO_REASONING,
            messages=[{"role": "user", "content": prompt}],
        )
        usage = response.usage
        return ModelResult(
            model, response.choices[0].message.content or "", time.perf_counter() - started,
            usage.prompt_tokens if usage else 0, usage.completion_tokens if usage else 0,
        )
    except Exception as error:  # show the failure in its column instead of crashing the page
        return ModelResult(model, "", time.perf_counter() - started, 0, 0, str(error)[:200])


def compare_models(
    prompt: str,
    models: Sequence[str],
    call: Callable[[str, str], Awaitable[ModelResult]],
) -> list[ModelResult]:
    async def gather() -> list[ModelResult]:
        return list(await asyncio.gather(*(call(model, prompt) for model in models)))

    # Streamlit already owns the main thread, so run a fresh event loop in a worker thread.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, gather()).result()


# Exercise 2: conversation export
def export_messages_json(messages: list[dict]) -> str:
    return json.dumps(
        {"exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "message_count": len(messages), "messages": messages},
        indent=2,
        ensure_ascii=False,
    )


# Exercise 3: image Q&A - base64 image + question in one user message
def build_image_message(image_bytes: bytes, mime_type: str, question: str) -> dict:
    if mime_type not in {"image/png", "image/jpeg"}:
        raise ValueError("Only PNG and JPG images are supported")
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}},
            {"type": "text", "text": question},
        ],
    }


# Exercise 4: usage analytics for the RAG chat app
@dataclass
class UsageStats:
    queries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    retrieval_latencies: list[float] = field(default_factory=list)

    def record(self, retrieval_seconds: float, input_tokens: int, output_tokens: int) -> None:
        self.queries += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.retrieval_latencies.append(retrieval_seconds)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def avg_retrieval_ms(self) -> float:
        if not self.retrieval_latencies:
            return 0.0
        return 1000 * sum(self.retrieval_latencies) / len(self.retrieval_latencies)


def stream_text(stream, usage_sink: dict | None = None):
    """Yield text deltas; capture the final usage chunk when stream_options include_usage is set."""
    for chunk in stream:
        if usage_sink is not None and getattr(chunk, "usage", None):
            usage_sink["input"] = chunk.usage.prompt_tokens
            usage_sink["output"] = chunk.usage.completion_tokens
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def run_local_tests() -> None:
    print("Exercise 1: two models called concurrently")

    async def fake_call(model: str, prompt: str) -> ModelResult:
        await asyncio.sleep(0.2)
        return ModelResult(model, f"{model} says hi", 0.2, len(prompt.split()), 3)

    started = time.perf_counter()
    results = compare_models("Explain RAG briefly", ["model-a", "model-b"], fake_call)
    elapsed = time.perf_counter() - started
    for result in results:
        print(f"  {result.model}: {result.text!r} in {result.latency_s}s, tokens in/out={result.input_tokens}/{result.output_tokens}")
    print(f"  Wall time {elapsed:.2f}s (< 0.4s means the calls ran concurrently)")
    assert [r.model for r in results] == ["model-a", "model-b"] and elapsed < 0.4

    print("\nExercise 2: export conversation to JSON")
    exported = export_messages_json([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}])
    print("  " + exported.replace("\n", "\n  ")[:200])
    assert json.loads(exported)["message_count"] == 2

    print("\nExercise 3: base64 image message")
    message = build_image_message(b"\x89PNG\r\n", "image/png", "What is in this image?")
    print(f"  image url prefix: {message['content'][0]['image_url']['url'][:40]}...")
    assert message["content"][0]["image_url"]["url"].startswith("data:image/png;base64,iVBORw0K")
    try:
        build_image_message(b"GIF89a", "image/gif", "?")
    except ValueError as error:
        print(f"  GIF rejected: {error}")

    print("\nExercise 4: usage analytics")
    stats = UsageStats()
    stats.record(0.120, 300, 80)
    stats.record(0.080, 250, 60)
    print(f"  queries={stats.queries} total_tokens={stats.total_tokens} avg_retrieval={stats.avg_retrieval_ms:.0f} ms")
    assert stats.total_tokens == 690 and round(stats.avg_retrieval_ms) == 100


def run_streamlit_app() -> None:
    import chromadb
    import streamlit as st
    from dotenv import load_dotenv
    from openai import AsyncOpenAI, OpenAI

    load_dotenv()
    st.set_page_config(page_title="Module 18 Exercises", page_icon="🧪", layout="wide")

    @st.cache_resource
    def get_client() -> OpenAI:
        return OpenAI(api_key=os.environ["OPEN_ROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")

    client = get_client()
    exercise = st.sidebar.radio(
        "Exercise",
        ["1. Model comparison", "2. Chat with export", "3. Image Q&A", "4. RAG chat with analytics"],
    )

    if exercise.startswith("1"):
        st.title("⚖️ Model Comparison")
        models = [st.text_input(f"Model {i + 1}", value=m) for i, m in enumerate(COMPARE_MODELS)]
        prompt = st.text_area("Prompt", "Explain retrieval-augmented generation in two sentences.")
        if st.button("Compare"):
            def call(model: str, text: str):
                async_client = AsyncOpenAI(api_key=os.environ["OPEN_ROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")
                return call_model_async(async_client, model, text)

            with st.spinner("Calling both models..."):
                results = compare_models(prompt, models, call)
            for column, result in zip(st.columns(len(results)), results):
                with column:
                    st.subheader(result.model)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Latency", f"{result.latency_s:.2f}s")
                    c2.metric("Input tok", result.input_tokens)
                    c3.metric("Output tok", result.output_tokens)
                    st.error(result.error) if result.error else st.markdown(result.text)

    elif exercise.startswith("2"):
        st.title("💬 Chat with Export")
        st.session_state.setdefault("ex2_messages", [])
        with st.sidebar:
            st.download_button(
                "Export conversation (JSON)",
                data=export_messages_json(st.session_state.ex2_messages),
                file_name="conversation.json",
                mime="application/json",
                disabled=not st.session_state.ex2_messages,
            )
        for msg in st.session_state.ex2_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        if user_input := st.chat_input("Type a message..."):
            st.session_state.ex2_messages.append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.markdown(user_input)
            with st.chat_message("assistant"):
                stream = client.chat.completions.create(
                    model=LLM_MODEL, max_tokens=1024, stream=True, extra_body=NO_REASONING,
                    messages=st.session_state.ex2_messages,
                )
                reply = st.write_stream(stream_text(stream))
            st.session_state.ex2_messages.append({"role": "assistant", "content": reply})
            st.rerun()  # refresh the sidebar download button with the new message

    elif exercise.startswith("3"):
        st.title("🖼️ Image Q&A")
        image = st.file_uploader("Upload a PNG or JPG", type=["png", "jpg", "jpeg"])
        question = st.text_input("Question", "Describe this image in detail.")
        if image is not None:
            st.image(image, width=320)
            if st.button("Ask"):
                mime = "image/png" if image.type == "image/png" else "image/jpeg"
                stream = client.chat.completions.create(
                    model=VISION_MODEL, max_tokens=1024, stream=True, extra_body=NO_REASONING,
                    messages=[build_image_message(image.getvalue(), mime, question)],
                )
                st.write_stream(stream_text(stream))

    else:
        st.title("📚 RAG Chat with Usage Analytics")
        st.session_state.setdefault("ex4_messages", [])
        st.session_state.setdefault("ex4_stats", UsageStats())
        st.session_state.setdefault("ex4_files", [])

        @st.cache_resource
        def get_collection():
            return chromadb.Client().get_or_create_collection("ex4_docs", metadata={"hnsw:space": "cosine"})

        collection = get_collection()

        def embed(texts: list[str]) -> list[list[float]]:
            resp = client.embeddings.create(model="openai/text-embedding-3-small", input=texts)
            return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]

        stats: UsageStats = st.session_state.ex4_stats
        with st.sidebar:
            for file in st.file_uploader("Upload .txt/.md", type=["txt", "md"], accept_multiple_files=True) or []:
                if file.name not in st.session_state.ex4_files:
                    text = file.read().decode("utf-8", errors="ignore")
                    chunks = [text[i:i + 500] for i in range(0, len(text), 450)]
                    collection.upsert(
                        ids=[f"{file.name}_{i}" for i in range(len(chunks))],
                        documents=chunks, embeddings=embed(chunks),
                    )
                    st.session_state.ex4_files.append(file.name)
            st.subheader("Session metrics")
            metrics_box = st.container()

        for msg in st.session_state.ex4_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        if question := st.chat_input("Ask about your documents..."):
            st.session_state.ex4_messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            started = time.perf_counter()
            docs = []
            if collection.count():
                docs = collection.query(query_embeddings=embed([question]), n_results=min(4, collection.count()))["documents"][0]
            retrieval_seconds = time.perf_counter() - started
            context = "\n\n---\n\n".join(docs) or "No documents indexed yet."
            usage: dict = {}
            with st.chat_message("assistant"):
                stream = client.chat.completions.create(
                    model=LLM_MODEL, max_tokens=1024, stream=True, extra_body=NO_REASONING,
                    stream_options={"include_usage": True},
                    messages=[{"role": "system", "content": f"Answer using ONLY this context:\n{context}"},
                              *st.session_state.ex4_messages],
                )
                reply = st.write_stream(stream_text(stream, usage))
            stats.record(retrieval_seconds, usage.get("input", 0), usage.get("output", 0))
            st.session_state.ex4_messages.append({"role": "assistant", "content": reply})

        with metrics_box:
            st.metric("Total queries", stats.queries)
            st.metric("Total tokens", stats.total_tokens)
            st.metric("Avg retrieval latency", f"{stats.avg_retrieval_ms:.0f} ms")


def _running_in_streamlit() -> bool:
    try:
        from streamlit import runtime

        return runtime.exists()
    except ImportError:
        return False


if __name__ == "__main__":
    if _running_in_streamlit():
        run_streamlit_app()
    else:
        run_local_tests()
        print("\nLocal Module 18 exercise tests passed.")
        print("Use `streamlit run module_18_exercises.py` to open the exercise apps.")
