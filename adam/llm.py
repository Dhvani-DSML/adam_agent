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
from collections.abc import Callable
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


class _AnswerStream:
    """Pulls the text of `finish(answer="...")` out of tool-call arguments while they are still arriving,
    so the final answer can be shown and spoken live instead of after the whole reply is complete."""

    KEY = re.compile(r'"answer"\s*:\s*"')

    def __init__(self, emit: Callable[[str], None]):
        self.emit, self.buf, self.sent = emit, "", 0

    def feed(self, piece: str) -> None:
        self.buf += piece
        m = self.KEY.search(self.buf)
        if not m:
            return
        raw = self.buf[m.end():]
        i = 0
        while i < len(raw):  # stop at the closing quote; cut off an escape sequence that is still incomplete
            if raw[i] == "\\":
                if i + 1 >= len(raw) or (raw[i + 1] == "u" and i + 6 > len(raw)):
                    raw = raw[:i]
                    break
                i += 2
                continue
            if raw[i] == '"':
                raw = raw[:i]
                break
            i += 1
        try:
            text = json.loads(f'"{raw}"')
        except ValueError:
            return
        if len(text) > self.sent:
            self.emit(text[self.sent:])
            self.sent = len(text)


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, temperature: float = 0.2, max_retries: int = 5,
                 fallback_models: list[str | tuple[str, str, str]] | None = None):
        if not api_key:
            raise LLMError("No API key found. Copy .env.example to .env and set your key (see README).")
        from openai import OpenAI  # imported here so tests never need the package

        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=120, max_retries=0)  # we retry ourselves
        self.model = model
        # Tried in order if a model is retired or out of quota. A plain string is another model on the same
        # provider; a (model, base_url, api_key) tuple is a model on a different provider.
        self.fallback_models = list(fallback_models or [])
        self.temperature = temperature
        self.max_retries = max_retries
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.calls = 0
        self.streaming = True  # switched off automatically if the provider cannot stream

    def _create(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, stream: bool = False):
        import openai

        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if stream:
            kwargs["stream"] = True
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

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             on_text: Callable[[str], None] | None = None) -> LLMReply:
        """One model call. With `on_text`, the reply is streamed: text (including the text of a
        `finish` answer) is passed to the callback as it is generated, which cuts the wait for the first words."""
        stream = on_text is not None and self.streaming
        while True:
            try:
                if stream:
                    try:
                        return self._chat_stream(messages, tools, on_text)
                    except LLMError as exc:
                        if exc.switchable:  # retired model / used-up quota: the model-fallback logic below handles it
                            raise
                        print(f"[llm] streaming was rejected ({exc}); using normal replies.")
                        self.streaming = stream = False
                    except Exception as exc:  # a provider that cannot stream: carry on without it
                        print(f"[llm] streaming unavailable ({type(exc).__name__}); using normal replies.")
                        self.streaming = stream = False
                resp = self._create(messages, tools)
                break
            except LLMError as exc:
                # Model retired (404) or its daily quota is used up: switch to the next configured model.
                if getattr(exc, "switchable", False) and self.fallback_models:
                    old, nxt = self.model, self.fallback_models.pop(0)
                    if isinstance(nxt, tuple):
                        from openai import OpenAI

                        self.model, base_url, api_key = nxt
                        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=120, max_retries=0)
                        self.streaming = True  # a different provider may stream even if the last one did not
                    else:
                        self.model = nxt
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

    def _chat_stream(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
                     on_text: Callable[[str], None]) -> LLMReply:
        content: list[str] = []
        slots: list[dict[str, Any]] = []
        for chunk in self._create(messages, tools, stream=True):
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                content.append(delta.content)
                on_text(delta.content)
            for tc in delta.tool_calls or []:
                index = tc.index or 0
                # Some providers (Gemini) number every parallel call 0, so a new id means a new call.
                slot = next((x for x in slots if x["index"] == index and (not tc.id or not x["id"] or tc.id == x["id"])), None)
                if slot is None:
                    slot = {"index": index, "id": tc.id, "name": "", "arguments": "", "extra": None, "answer": None}
                    slots.append(slot)
                slot["id"] = slot["id"] or tc.id
                if tc.function and tc.function.name and not slot["name"]:
                    slot["name"] = tc.function.name
                    if slot["name"] == "finish":
                        slot["answer"] = _AnswerStream(on_text)
                if tc.function and tc.function.arguments:
                    slot["arguments"] += tc.function.arguments
                    if slot["answer"]:
                        slot["answer"].feed(tc.function.arguments)
                slot["extra"] = slot["extra"] or tc.model_dump().get("extra_content")
        self.calls += 1
        calls = [ToolCall(id=x["id"] or f"call_{uuid.uuid4().hex[:12]}", name=x["name"], arguments=x["arguments"] or "{}",
                          extra=x["extra"]) for x in slots if x["name"]]
        return LLMReply(content="".join(content) or None, tool_calls=calls)
