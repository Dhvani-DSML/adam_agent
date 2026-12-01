"""LLM client tests against a tiny local fake of the OpenAI chat-completions API."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from jarvis.llm import LLMClient, LLMError, _retry_after


def ok(content=None, tool_calls=None):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return 200, {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                 "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}}


ROUTES = {
    "retired-model": (404, {"error": {"message": "This model is no longer available to new users", "code": 404}}),
    # Gemini's real shape: a JSON *list*, so the SDK's error message is only "Error code: 429".
    "empty-model": (429, [{"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message":
                    "Quota exceeded. Generate content requests per day limit exceeded on Free Tier. Please retry in 2h48m48s."}}]),
    "good-model": ok(tool_calls=[{"id": "", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}]),
    "gemini-3": ok(tool_calls=[{"id": "t1", "type": "function", "function": {"name": "get_time", "arguments": "{}"},
                                "extra_content": {"google": {"thought_signature": "sig123"}}}]),
}


@pytest.fixture
def server():
    seen, bodies = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body["model"])
            bodies.append(body)
            status, payload = ROUTES[body["model"]]
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # /models
            data = json.dumps({"object": "list", "data": [{"id": "good-model", "object": "model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1", seen, bodies
    httpd.shutdown()


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")


def test_falls_back_when_model_retired_or_out_of_quota(server):
    url, seen, _ = server
    llm = LLMClient(url, "k", "retired-model", fallback_models=["empty-model", "good-model"], max_retries=2)
    reply = llm.chat([{"role": "user", "content": "hi"}])
    assert seen == ["retired-model", "empty-model", "good-model"]
    assert llm.model == "good-model"
    assert reply.tool_calls[0].name == "get_time" and reply.tool_calls[0].id  # missing id was filled in
    assert llm.total_prompt_tokens == 7


def test_retired_model_error_lists_available_models(server):
    url, _, _ = server
    with pytest.raises(LLMError, match="good-model"):
        LLMClient(url, "k", "retired-model", max_retries=1).chat([{"role": "user", "content": "hi"}])


def test_retry_after_parsing():
    class Fake(Exception):
        body = [{"error": {"details": [{"@type": "RetryInfo", "retryDelay": "31s"}]}}]

    assert _retry_after(Fake("Error code: 429")) == 31
    assert _retry_after(Exception("Please retry in 2h59m.")) == 2 * 3600 + 59 * 60
    assert _retry_after(Exception("retry in 12.5s")) == 12.5
    assert _retry_after(Exception("slow down")) is None


def test_provider_extra_fields_are_echoed_back(server):
    """Gemini 3 rejects a follow-up request unless each tool call's thought_signature is sent back."""
    url, _, bodies = server
    llm = LLMClient(url, "k", "gemini-3")
    reply = llm.chat([{"role": "user", "content": "time?"}])
    history = [{"role": "user", "content": "time?"}, reply.as_message(),
               {"role": "tool", "tool_call_id": "t1", "content": "noon"}]
    llm.chat(history)
    sent = bodies[-1]["messages"][1]["tool_calls"][0]
    assert sent["extra_content"] == {"google": {"thought_signature": "sig123"}}
