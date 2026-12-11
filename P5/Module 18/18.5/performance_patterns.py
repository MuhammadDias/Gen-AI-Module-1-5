# Correct use of @st.cache_resource and @st.cache_data - run with: streamlit run performance_patterns.py
import json
import tempfile
import time
from pathlib import Path

import chromadb
import streamlit as st


# @st.cache_resource: for objects that are NOT serialisable
# (API clients, DB connections, loaded models)
# Created once per server process, shared across all sessions
@st.cache_resource
def get_vector_store(persist_dir: str = str(Path(tempfile.gettempdir()) / "chroma")):  # book: "/tmp/chroma"
    client = chromadb.PersistentClient(path=persist_dir)
    return client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})


# @st.cache_data: for serialisable data (DataFrames, dicts, lists)
# Cached per unique set of arguments, per session
@st.cache_data(ttl=3600)  # expire after 1 hour
def load_benchmark_results(filepath: str) -> list[dict]:
    with open(filepath) as f:
        return json.load(f)


# Progress indicators for long operations
def index_with_progress(texts: list[str], filenames: list[str]) -> None:
    progress = st.progress(0, text="Indexing documents...")
    status = st.empty()
    for i, (text, name) in enumerate(zip(texts, filenames)):
        status.caption(f"Processing {name}...")
        # ... indexing logic ...
        time.sleep(0.3)  # stand-in for chunk + embed + store
        progress.progress((i + 1) / len(texts), text=f"Indexed {i + 1}/{len(texts)}")
    progress.empty()
    status.empty()
    st.success(f"Indexed {len(texts)} documents.")


if __name__ == "__main__":
    st.title("Performance patterns")
    collection = get_vector_store()
    st.write(f"Cached vector store: `{collection.name}` ({collection.count()} items)")

    results_file = Path(__file__).resolve().parents[3] / "results.json"  # repo-level sample data
    if results_file.exists():
        st.write("Cached benchmark data:", load_benchmark_results(str(results_file)))

    if st.button("Index 5 demo documents"):
        index_with_progress([f"text {i}" for i in range(5)], [f"doc_{i}.txt" for i in range(5)])
