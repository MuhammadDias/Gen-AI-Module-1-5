# components/sidebar.py - shared sidebar component
import streamlit as st

from utils.clients import get_model


def render_sidebar(session_key: str | None = None) -> dict:
    """Common settings shown on every page; returns the chosen values."""
    with st.sidebar:
        st.header("Settings")
        st.caption(f"Model: `{get_model()}`")
        temperature = st.slider("Temperature", 0.0, 1.0, 0.7, step=0.05, key=f"temp_{session_key}")
        if session_key and st.button("Clear conversation", key=f"clear_{session_key}"):
            st.session_state[session_key] = []
            st.rerun()
    return {"temperature": temperature}
