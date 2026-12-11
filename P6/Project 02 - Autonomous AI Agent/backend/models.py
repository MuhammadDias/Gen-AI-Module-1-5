# backend/models.py - Pydantic request/response models (the book defines these in main.py)
import os

from pydantic import BaseModel, Field

DEFAULT_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning:free")


class QueryRequest(BaseModel):
    query:      str          = Field(..., min_length=1, max_length=10_000)
    session_id: str          = Field(default="default", max_length=128)
    model:      str          = Field(default=DEFAULT_MODEL)  # book: "claude-sonnet-4-5"


class QueryResponse(BaseModel):
    answer:      str
    tool_calls:  list[dict]
    iterations:  int
    session_id:  str
    latency_ms:  float
