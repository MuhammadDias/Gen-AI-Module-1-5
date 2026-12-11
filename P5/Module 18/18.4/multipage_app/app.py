# app.py - entry point (Home page). Run with: streamlit run app.py
import streamlit as st

from components.sidebar import render_sidebar

st.set_page_config(page_title="AI Toolkit", page_icon="🧠", layout="wide")
st.title("🧠 AI Toolkit")
render_sidebar()

st.markdown(
    """
Choose a page from the sidebar:

- **Chat** - streaming chat with the configured LLM
- **RAG** - upload `.txt` / `.md` files and ask questions about them
- **Evaluation** - score an answer for faithfulness with LLM-as-judge
"""
)
