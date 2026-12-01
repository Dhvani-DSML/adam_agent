"""Thin wrapper around any OpenAI-compatible chat-completions endpoint.

The agent only ever talks to `LLMClient.chat()`, and gets back a small
`LLMReply` object. That boundary is what lets the tests swap in a scripted
fake model, and what would let us swap providers or frameworks later.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string, exactly as the model produced it
    # Provider-specific fields that must be echoed back on the next request, e.g. Gemini 3's
    # `extra_content.google.thought_signature` (without it Gemini rejects the follow-up call).
    extra: dict[str, Any] | None = None

    def parsed_args(self) -> dict[str, Any]:
        """Parse arguments; raise ValueError with a readable message if the model sent bad JSON."""
        if not self.arguments or not self.arguments.strip():
            return {}
        try:
            value = json.loads(self.arguments)
        except json.JSONDecodeError as exc:
            raise ValueError(f"arguments were not valid JSON ({exc.msg})") from exc
        if not isinstance(value, dict):
            raise ValueError("arguments must be a JSON object")
        return value


@dataclass
class LLMReply:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def as_message(self) -> dict[str, Any]:
        """The assistant message to append to the conversation history."""
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments or "{}"},
                 **({"extra_content": c.extra} if c.extra else {})}
                for c in self.tool_calls
            ]
        return msg


class LLMError(RuntimeError):
    def __init__(self, message: str, switchable: bool = False, reason: str = ""):
        super().__init__(message)
        self.switchable = switchable  # True when another model might work (retired model, daily quota)
        self.reason = reason


def _error_text(exc: Exception) -> str:
    """Full error text. Some providers (Gemini) send the error body as a JSON list, which the SDK
    reduces to just "Error code: 429", so the useful details only live in `exc.body`."""
    body = getattr(exc, "body", None)
    return f"{exc} {json.dumps(body, default=str) if body is not None else ''}"


def _retry_after(exc: Exception) -> float | None:
    """Seconds the provider asked us to wait, if it said so (Retry-After header, "retry in 1h2m3s", retryDelay)."""
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    if headers.get("retry-after"):
        try:
            return float(headers["retry-after"])
        except ValueError:
            pass
    text = _error_text(exc)
    m = re.search(r"retry in\s*(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:(\d+(?:\.\d+)?)s)?", text, re.I)
    if m and any(m.groups()):
        h, mins, secs = (float(g) if g else 0.0 for g in m.groups())
        return h * 3600 + mins * 60 + secs
    m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', text)
    return float(m.group(1)) if m else None


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, temperature: float = 0.2, max_retries: int = 5,
                 fallback_models: list[str] | None = None):
        if not api_key:
            raise LLMError("No API key found. Copy .env.example to .env and set your key (see README).")
        from openai import OpenAI  # imported here so tests never need the package

        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=120, max_retries=0)  # we retry ourselves
        self.model = model
        self.fallback_models = list(fallback_models or [])  # tried in order if a model is retired or out of quota
        self.temperature = temperature
        self.max_retries = max_retries
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.calls = 0

    def _create(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None):
        import openai

        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        delay = 2.0
        for attempt in range(1, self.max_retries + 1):
            try:
                return self._client.chat.completions.create(**kwargs)
            except openai.NotFoundError as exc:
                raise LLMError(f"Model '{self.model}' not found or retired: {_error_text(exc)[:400]}. {self._available_models()}",
                               switchable=True, reason="model not found") from exc
            except openai.RateLimitError as exc:
                wait = _retry_after(exc)
                text = _error_text(exc).lower()
                daily = "per day" in text or "perday" in text
                if daily or (wait is not None and wait > 120):
                    raise LLMError(f"Quota for '{self.model}' is used up: {_error_text(exc)[:600]}",
                                   switchable=True, reason="quota exhausted") from exc
                if attempt == self.max_retries:
                    raise LLMError(f"Rate-limited after {attempt} attempts: {_error_text(exc)[:600]}") from exc
                time.sleep(wait if wait is not None else delay)  # per-minute limits: wait as asked, else back off
                delay = min(delay * 2, 60)
            except (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as exc:
                if attempt == self.max_retries:
                    raise LLMError(f"LLM call failed after {attempt} attempts: {exc}") from exc
                time.sleep(delay)  # exponential backoff for transient errors
                delay = min(delay * 2, 60)
            except openai.APIError as exc:  # bad request, auth: retrying won't help
                raise LLMError(f"LLM request rejected: {_error_text(exc)[:800]}") from exc
        raise LLMError("LLM call failed")  # unreachable; keeps type checkers happy

    def _available_models(self) -> str:
        try:
            ids = sorted(m.id.split("/")[-1] for m in self._client.models.list())
        except Exception:
            return "Set LLM_MODEL in .env to a model your provider offers."
        return "Set LLM_MODEL in .env to one of: " + ", ".join(ids[:40])

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMReply:
        while True:
            try:
                resp = self._create(messages, tools)
                break
            except LLMError as exc:
                # Model retired (404) or its daily quota is used up: switch to the next configured model.
                if getattr(exc, "switchable", False) and self.fallback_models:
                    old, self.model = self.model, self.fallback_models.pop(0)
                    print(f"[llm] {old} unavailable ({exc.reason}); switching to {self.model}")
                    continue
                raise

        self.calls += 1
        choice = resp.choices[0].message
        calls = [
            # Some providers omit tool-call ids; the API needs them to pair results, so make one up.
            ToolCall(id=tc.id or f"call_{uuid.uuid4().hex[:12]}", name=tc.function.name,
                     arguments=tc.function.arguments or "{}", extra=tc.model_dump().get("extra_content"))
            for tc in (choice.tool_calls or [])
        ]
        reply = LLMReply(content=choice.content, tool_calls=calls)
        if resp.usage:
            reply.prompt_tokens = resp.usage.prompt_tokens or 0
            reply.completion_tokens = resp.usage.completion_tokens or 0
            self.total_prompt_tokens += reply.prompt_tokens
            self.total_completion_tokens += reply.completion_tokens
        return reply
