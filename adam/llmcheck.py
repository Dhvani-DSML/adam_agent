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
    """Check the main model, then every configured fallback (API keys are never printed)."""
    s = Settings.from_env()
    ok = check_model("main", s.base_url, s.api_key, s.model, s.temperature)
    for fb in s.fallback_models:
        model, base_url, key = fb if isinstance(fb, tuple) else (fb, s.base_url, s.api_key)
        check_model("fallback", base_url, key, model, s.temperature)
    skipped = [x.strip() for x in __import__("os").getenv("LLM_FALLBACK_MODELS", "").split(",") if x.strip()]
    if len(skipped) > len(s.fallback_models):
        print(f"\nNote: {len(skipped) - len(s.fallback_models)} fallback entr(y/ies) were skipped because that provider's "
              "API key is not set in .env.")
    return 0 if ok else 1


def check_model(label: str, base_url: str, api_key: str, model: str, temperature: float) -> bool:
    host = base_url.split("//")[-1].split("/")[0]
    print(f"\n[{label}] model: {model}   endpoint: {host}")
    try:
        llm = LLMClient(base_url, api_key, model, temperature, max_retries=2)
    except LLMError as exc:
        print(f"FAIL setup: {exc}")
        return False
    results = []
    last_error: list = []

    def check(name, fn):
        t0 = time.time()
        try:
            note = fn()
            results.append(True)
            print(f"PASS {name} ({time.time() - t0:.1f}s) {note}")
        except Exception as exc:
            last_error.append(exc)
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
    if not results[0] and last_error and "not found" in str(last_error[-1]):
        print("   " + llm._available_models().replace("Set LLM_MODEL in .env to one of:", "Models this key can use:"))
    check("tool calling", tools)
    check("streaming", streaming)
    usable = results[:2] == [True, True]
    print("=> usable with ADAM" if usable else "=> NOT usable with ADAM (chat and tool calling are required)")
    return usable


if __name__ == "__main__":
    raise SystemExit(main())
