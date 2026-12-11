# utils/clients.py
import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def get_secret(name: str, default: str | None = None) -> str:
    """Read from .streamlit/secrets.toml first, then fall back to environment variables."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:  # no secrets.toml present
        pass
    value = os.getenv(name, default)
    if value is None:
        raise KeyError(f"Missing secret: {name}")
    return value


def get_model() -> str:
    return get_secret("LLM_MODEL", "nvidia/nemotron-3.5-lightning:free")


# Book: get_anthropic_client() -> anthropic.Anthropic(api_key=st.secrets["ANTHROPIC_API_KEY"])
@st.cache_resource
def get_llm_client() -> OpenAI:
    return OpenAI(api_key=get_secret("OPEN_ROUTER_API_KEY"), base_url=OPENROUTER_BASE_URL)


# Book: get_openai_client() -> OpenAI(api_key=st.secrets["OPENAI_API_KEY"]) (used for embeddings)
@st.cache_resource
def get_openai_client() -> OpenAI:
    return OpenAI(api_key=get_secret("OPEN_ROUTER_API_KEY"), base_url=OPENROUTER_BASE_URL)


def stream_text(stream):
    """Yield only the text deltas of an OpenAI-compatible stream."""
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
