# chat_app.py - run with: streamlit run chat_app.py
import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

st.set_page_config(page_title="AI Chat", page_icon="🤖", layout="centered")
st.title("AI Chat")

DEFAULT_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning:free")


# ── Client (cached - created once per server process) ─────────────────────
# Book uses anthropic.Anthropic; here an OpenAI-compatible client talks to OpenRouter.
@st.cache_resource
def get_client() -> OpenAI:
    return OpenAI(api_key=os.environ["OPEN_ROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")


def stream_text(stream):
    """Yield only the text deltas (the equivalent of Anthropic's stream.text_stream)."""
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


client = get_client()

# ── Session state initialisation ──────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role": str, "content": str}

# ── Sidebar settings ──────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    model = st.selectbox(
        "Model",
        [DEFAULT_MODEL, "nvidia/nemotron-3.5-super-vl:free", "google/gemma-4-31b-it:free"],
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, step=0.05)
    max_tokens = st.number_input("Max tokens", min_value=64, max_value=4096, value=1024, step=64)
    system_prompt = st.text_area(
        "System prompt",
        value="You are a helpful and concise AI assistant.",
        height=100,
    )
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

# ── Render existing messages ──────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Handle new user input ─────────────────────────────────────────────────
if user_input := st.chat_input("Type a message..."):
    # Add and display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Stream assistant response
    with st.chat_message("assistant"):
        stream = client.chat.completions.create(
            model=model,
            max_tokens=int(max_tokens),
            temperature=temperature,
            stream=True,
            extra_body={"reasoning": {"enabled": False}},
            messages=[{"role": "system", "content": system_prompt}, *st.session_state.messages],
        )
        response_text = st.write_stream(stream_text(stream))

    st.session_state.messages.append({"role": "assistant", "content": response_text})
