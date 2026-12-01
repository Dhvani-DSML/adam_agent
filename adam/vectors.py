"""Semantic (vector) memory: find saved facts by meaning, not only by shared words.

"I avoid meat" should be found when the goal says "suggest a vegetarian dinner". Each fact is turned into an
embedding vector by the provider's embeddings endpoint (the same OpenAI-compatible API ADAM already uses); the
vectors are stored next to the memory, in Redis when ADAM_REDIS_URL is set, otherwise in data/vectors.json, and a
goal is matched to facts by cosine similarity. With a few hundred facts a plain loop is instant, so no vector
database module is needed: ordinary Redis is enough.

If embeddings are unavailable (no key, quota, network) memory silently falls back to keyword matching.
"""

from __future__ import annotations

import hashlib
import math
import os
from typing import Any

# provider -> default embedding model on its OpenAI-compatible endpoint (override with ADAM_EMBED_MODEL)
EMBED_MODELS = {"gemini": "gemini-embedding-001", "openai": "text-embedding-3-small", "ollama": "nomic-embed-text"}


class Embedder:
    def __init__(self, base_url: str, api_key: str, model: str, client: Any = None):
        self.model = model
        if client is None:
            from openai import OpenAI

            client = OpenAI(base_url=base_url or None, api_key=api_key or "none", timeout=15, max_retries=1)
        self._client = client

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self._client.embeddings.create(model=self.model, input=texts)
        return [list(item.embedding) for item in resp.data]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def fact_key(text: str) -> str:
    return hashlib.sha1(text.strip().lower().encode("utf-8")).hexdigest()[:16]


def make_embedder(settings: Any) -> Embedder | None:
    """ADAM_VECTOR_MEMORY: auto (on when Redis is configured), on, or off."""
    mode = os.getenv("ADAM_VECTOR_MEMORY", "auto").strip().lower()
    if mode in ("off", "0", "false", "no"):
        return None
    if mode == "auto" and not os.getenv("ADAM_REDIS_URL", "").strip():
        return None
    model = os.getenv("ADAM_EMBED_MODEL", "").strip() or EMBED_MODELS.get(settings.provider, "")
    if not model or not (settings.api_key or settings.provider == "ollama"):
        return None
    try:
        return Embedder(settings.base_url, settings.api_key, model)
    except Exception:
        return None
