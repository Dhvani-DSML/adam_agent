"""Agent-loop tests. A scripted fake LLM stands in for the real model so the
control flow (planning, tool execution, safety gate, self-review, budget) can be
tested offline and deterministically. The real agent never uses this fake."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jarvis.agent import Agent
from jarvis.config import Settings
from jarvis.display import Display
from jarvis.llm import LLMReply, ToolCall


class ScriptedLLM:
    """Returns pre-written replies in order; records what it was sent."""

    model = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def chat(self, messages, tools=None):
        self.requests.append({"messages": [dict(m) for m in messages], "tools": tools})
        if not self.replies:
            return LLMReply(content="(script exhausted)")
        return self.replies.pop(0)


def call(name, n=0, **args):
    return ToolCall(id=f"c{name}{n}", name=name, arguments=json.dumps(args))


def tools(*calls, content=None):
    return LLMReply(content=content, tool_calls=list(calls))


APPROVE = LLMReply(content='{"approved": true, "feedback": "complete"}')
REJECT = LLMReply(content='{"approved": false, "feedback": "you never saved the file"}')


class RecordingDisplay(Display):
    def __init__(self, allow=False):
        self.allow = allow
        self.confirms = []

    def confirm(self, name, args):
        self.confirms.append(name)
        return self.allow


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    s = Settings(workspace=tmp_path / "ws", data_dir=tmp_path / "data", runs_dir=tmp_path / "runs", max_steps=6)
    s.ensure_dirs()
    return s


def test_plans_acts_reviews_and_finishes(settings):
    llm = ScriptedLLM([
        tools(call("make_plan", steps=[{"step": "compute", "status": "in_progress"}, {"step": "save", "status": "pending"}])),
        tools(call("calculator", expression="1200*3")),
        tools(call("write_file", path="notes/total.md", content="Total: 3600")),
        tools(call("finish", answer="Total is 3600, saved to notes/total.md")),
        APPROVE,
    ])
    agent = Agent(llm, settings)
    result = agent.run("What is 1200*3? Save it.")
    assert result.status == "done"
    assert "3600" in result.answer
    assert (settings.workspace / "notes/total.md").read_text() == "Total: 3600"
    assert agent.plan[0]["step"] == "compute"
    # The calculator's real output reached the model as an observation.
    tool_msgs = [m for m in llm.requests[3]["messages"] if m["role"] == "tool"]
    assert any("= 3600" in m["content"] for m in tool_msgs)
    # The episode was stored in long-term memory.
    assert agent.memory.episodes[-1]["goal"].startswith("What is 1200*3")


def test_self_review_sends_work_back(settings):
    llm = ScriptedLLM([
        tools(call("finish", answer="Done!")),
        REJECT,
        tools(call("write_file", path="a.txt", content="x")),
        tools(call("finish", n=1, answer="Saved a.txt")),
        APPROVE,
    ])
    result = Agent(llm, settings).run("save x to a.txt")
    assert result.reflections == 1
    assert result.answer == "Saved a.txt"
    rejected = [m for m in llm.requests[2]["messages"] if m["role"] == "tool"]
    assert "never saved the file" in rejected[-1]["content"]


def test_risky_action_needs_approval_and_decline_is_respected(settings):
    (settings.workspace / "keep.txt").write_text("important")
    display = RecordingDisplay(allow=False)
    llm = ScriptedLLM([tools(call("delete_file", path="keep.txt")), tools(call("finish", answer="I did not delete it.")), APPROVE])
    Agent(llm, settings, display).run("delete keep.txt")
    assert display.confirms == ["delete_file"]
    assert (settings.workspace / "keep.txt").exists()


def test_autonomous_mode_denies_risky_actions_without_asking(settings):
    display = RecordingDisplay(allow=True)
    llm = ScriptedLLM([tools(call("run_python", code="print(1)")), tools(call("finish", answer="skipped")), APPROVE])
    Agent(llm, settings, display, interactive=False).run("run code")
    assert display.confirms == []
    obs = [m for m in llm.requests[1]["messages"] if m["role"] == "tool"][-1]["content"]
    assert obs.startswith("Denied")


def test_auto_approve_lets_risky_tool_run(settings):
    settings.auto_approve = {"run_python"}
    llm = ScriptedLLM([tools(call("run_python", code="print(6*7)")), tools(call("finish", answer="42")), APPROVE])
    Agent(llm, settings, RecordingDisplay()).run("compute")
    obs = [m for m in llm.requests[1]["messages"] if m["role"] == "tool"][-1]["content"]
    assert "42" in obs


def test_repeated_identical_calls_are_blocked(settings):
    def same(n):
        return tools(call("list_files", n, folder="."))

    llm = ScriptedLLM([same(0), same(1), same(2), tools(call("finish", answer="ok")), APPROVE])
    Agent(llm, settings).run("look around")
    third = [m for m in llm.requests[3]["messages"] if m["role"] == "tool"][-1]["content"]
    assert "exact call several times" in third


def test_bad_json_arguments_become_an_observation(settings):
    bad = LLMReply(content=None, tool_calls=[ToolCall(id="x", name="calculator", arguments="{oops")])
    llm = ScriptedLLM([bad, tools(call("finish", answer="recovered")), APPROVE])
    result = Agent(llm, settings).run("calc")
    assert result.status == "done"
    obs = [m for m in llm.requests[1]["messages"] if m["role"] == "tool"][-1]["content"]
    assert "not valid JSON" in obs


def test_step_budget_forces_a_final_answer(settings):
    settings.max_steps = 3
    llm = ScriptedLLM([tools(call("get_time", n)) for n in range(3)] + [LLMReply(content="Best effort answer.")])
    result = Agent(llm, settings).run("never ending task")
    assert result.status == "budget_exhausted"
    assert result.answer == "Best effort answer."
    assert llm.requests[-1]["tools"] is None


def test_plain_text_answer_is_reviewed_and_accepted(settings):
    llm = ScriptedLLM([LLMReply(content="Hello, sir."), APPROVE])
    result = Agent(llm, settings).run("say hi")
    assert result.answer == "Hello, sir." and result.status == "done"


def test_memory_is_injected_into_prompt(settings):
    llm = ScriptedLLM([tools(call("remember", fact="User is vegetarian", category="preference")),
                       tools(call("finish", answer="Noted.")), APPROVE,
                       LLMReply(content="Paneer tikka."), APPROVE])
    agent = Agent(llm, settings)
    agent.run("I'm vegetarian, remember that")
    agent.run("suggest a dinner recipe for a vegetarian")
    system_prompt = llm.requests[3]["messages"][0]["content"]
    assert "User is vegetarian" in system_prompt
    assert "remember that" in system_prompt  # the previous episode is listed


def test_trace_files_written(settings):
    llm = ScriptedLLM([tools(call("get_time")), tools(call("finish", answer="It is now.")), APPROVE])
    result = Agent(llm, settings).run("what time is it")
    md = Path(result.trace_file)
    assert md.exists() and "Final answer" in md.read_text()
    events = [json.loads(line)["event"] for line in md.with_suffix(".jsonl").read_text().splitlines()]
    assert events[0] == "start" and events[-1] == "finish" and "tool" in events and "review" in events
