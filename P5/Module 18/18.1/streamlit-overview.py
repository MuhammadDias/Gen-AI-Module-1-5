"""Streamlit turns Python scripts into interactive web apps with no HTML, CSS, or JavaScript."""

FEATURES = {
    "Chat primitives": "st.chat_message and st.chat_input render a proper chat UI in minutes",
    "Session state": "persists conversation history across reruns within a user session",
    "Streaming": "st.write_stream displays LLM tokens as they arrive",
    "File upload": "built-in widget for PDFs, images, CSVs",
    "Caching": "@st.cache_resource caches expensive objects (model clients, vector stores) across sessions",
}

EXECUTION_MODEL = (
    "Every Streamlit script re-runs top to bottom on every user interaction. "
    "Session state is the mechanism for preserving data between reruns."
)


if __name__ == "__main__":
    for feature, description in FEATURES.items():
        print(f"{feature}: {description}")
    print(f"\n{EXECUTION_MODEL}")
    print("\nRun any Streamlit app: streamlit run app.py")
    print("Open http://localhost:8501 in your browser.")
