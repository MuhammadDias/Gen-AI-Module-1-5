# src/config.py - settings from environment
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPEN_ROUTER_API_KEY = os.getenv("OPEN_ROUTER_API_KEY", "")
DEFAULT_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning:free")
EMBEDDING_MODEL = "openai/text-embedding-3-small"

# Book allows Claude / GPT model names; this project only routes OpenRouter models.
ALLOWED_MODELS = {
    DEFAULT_MODEL,
    "nvidia/nemotron-3.5-lightning:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "google/gemma-4-31b-it:free",
}

API_KEYS = set(os.getenv("API_KEYS", "dev-key-123").split(","))
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")
APP_VERSION = os.getenv("APP_VERSION", "1.0.0")
INTERACTIONS_DB = os.getenv("INTERACTIONS_DB", str(Path(tempfile.gettempdir()) / "interactions.db"))

# Disable hidden reasoning so max_tokens is spent on the answer (reasoning models return empty text otherwise).
NO_REASONING = {"reasoning": {"enabled": False}}
