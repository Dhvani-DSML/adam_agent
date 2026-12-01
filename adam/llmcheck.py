"""`python -m adam.llmcheck`: checks that the configured model can drive ADAM.

ADAM needs three things from a model: ordinary chat, tool calling (the core of the agent loop) and, for
live answers, streaming. Run it after changing LLM_PROVIDER / LLM_MODEL in .env to see which work.
"""

from __future__ import annotations

import time

from . import config  # noqa: F401  (loads .env)
from .config import Settings
from .llm import LLMClient, LLMError

TOOL = {"type": "function", "function": {
    "name": "get_time", "description": "Current date and time in an IANA timezone.",
    "parameters": {"type": "object", "properties": {"timezone": {"type": "string"}}, "required": ["timezone"]}}}


def main() -> int:
    s = Settings.from_env()
    print(f"Provider: {s.provider}   Model: {s.model}   Endpoint: {s.base_url}")
    try:
        llm = LLMClient(s.base_url, s.api_key, s.model, s.temperature, max_retries=2)
    except LLMError as exc:
        print(f"FAIL setup: {exc}")
        return 1
    results = []

    def check(name, fn):
        t0 = time.time()
        try:
            note = fn()
            results.append(True)
            print(f"PASS {name} ({time.time() - t0:.1f}s) {note}")
        except Exception as exc:
            results.append(False)
            print(f"FAIL {name}: {str(exc)[:300]}")

    def chat():
        reply = llm.chat([{"role": "user", "content": "Reply with exactly the word: ready"}])
        if not (reply.content or "").strip():
            raise RuntimeError("empty reply")
        return f"-> {reply.content.strip()[:40]!r}"

    def tools():
        reply = llm.chat([{"role": "user", "content": "What time is it in Tokyo? Use the tool."}], [TOOL])
        call = next((c for c in reply.tool_calls if c.name == "get_time"), None)
        if not call:
            raise RuntimeError("the model did not call the tool; ADAM's agent loop needs tool calling")
        return f"-> get_time({call.parsed_args()})"

    def streaming():
        pieces: list[str] = []
        llm.chat([{"role": "user", "content": "Count from 1 to 5 in words."}], on_text=pieces.append)
        if not llm.streaming:
            raise RuntimeError("provider rejected streaming; ADAM falls back to normal replies")
        return f"-> {len(pieces)} pieces"

    check("chat", chat)
    check("tool calling", tools)
    check("streaming", streaming)
    print("\nUsable with ADAM." if results[:2] == [True, True] else "\nNot usable with ADAM: tool calling is required.")
    return 0 if results[:2] == [True, True] else 1


if __name__ == "__main__":
    raise SystemExit(main())
