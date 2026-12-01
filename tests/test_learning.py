"""Feedback loop and environment adaptation."""

from __future__ import annotations

import pytest
from test_agent import APPROVE, REJECT, ScriptedLLM, call, tools

from adam.agent import Agent
from adam.config import Settings
from adam.display import Display
from adam.learning import EnvProfile, Lessons, apply_feedback
from adam.voice import Voice
from adam.watch import Watcher


def settings_for(tmp_path, **kw):
    s = Settings(workspace=tmp_path / "ws", data_dir=tmp_path / "data", runs_dir=tmp_path / "runs", **kw)
    s.ensure_dirs()
    return s


@pytest.fixture
def settings(tmp_path):
    return settings_for(tmp_path, max_steps=6)


def test_lessons_dedupe_rank_and_fade(tmp_path):
    ls = Lessons(tmp_path)
    ls.add("Give temperatures in Celsius", "user")
    again = ls.add("give temperatures in celsius please", "user")        # near-duplicate: reinforced, not duplicated
    assert len(ls.items) == 1 and again["score"] == 2
    ls.add("For trip goals, always include a budget table", "reviewer")
    assert [i["text"] for i in ls.relevant("plan a goa trip")][0].startswith("For trip goals")
    assert any("celsius" in i["text"].lower() for i in ls.relevant("something unrelated"))  # the user's general rule still applies
    assert ls.rate([2], -1) == 0 and ls.rate([2], -1) == 0 and ls.rate([2], -1) == 1   # 1 -> 0 -> -1 -> -2: forgotten
    assert Lessons(tmp_path).items == ls.items                                           # persisted


def test_reviewer_objection_becomes_a_lesson_and_reaches_the_next_prompt(settings):
    llm = ScriptedLLM([tools(call("finish", answer="Done.")), REJECT,
                       tools(call("write_file", path="a.txt", content="x")),
                       tools(call("finish", answer="Saved a.txt.")), APPROVE])
    agent = Agent(llm, settings)
    result = agent.run("save my shopping list to a file")
    assert result.status == "done" and result.reflections == 1
    assert any("never saved the file" in i["text"] and i["source"] == "reviewer" for i in agent.lessons.items)
    follow_up = ScriptedLLM([tools(call("finish", answer="ok")), APPROVE])
    Agent(follow_up, settings).run("save my shopping list to a file")
    assert "never saved the file" in follow_up.requests[0]["messages"][0]["content"]


def test_user_feedback_commands(settings):
    agent = Agent(ScriptedLLM([tools(call("finish", answer="It is 30 F.")), APPROVE]), settings)
    assert "Nothing to rate" in apply_feedback(agent.lessons, agent.last_run, False)
    agent.run("what is the weather in Pune")
    msg = apply_feedback(agent.lessons, agent.last_run, False, "use Celsius, never Fahrenheit")
    assert "Saved as a lesson" in msg
    next_llm = ScriptedLLM([tools(call("finish", answer="30 C.")), APPROVE])
    Agent(next_llm, settings).run("weather in Goa")
    assert "use Celsius" in next_llm.requests[0]["messages"][0]["content"]


def test_agent_can_save_a_lesson_from_a_correction(settings):
    llm = ScriptedLLM([tools(call("save_lesson", lesson="Keep replies under five lines")),
                       tools(call("finish", answer="Noted.")), APPROVE])
    agent = Agent(llm, settings)
    agent.run("that was too long, keep it short from now on")
    assert [i["text"] for i in agent.lessons.items] == ["Keep replies under five lines"]


def test_environment_profile_notices_failing_tools(tmp_path):
    env = EnvProfile(tmp_path)
    env.record_tool("send_email", "ERROR: RuntimeError: Could not reach Gmail's mail server")
    assert env.notes() == []                                   # one failure is not a pattern yet
    env.record_tool("send_email", "ERROR: RuntimeError: Could not reach Gmail's mail server")
    env.record_tool("calculator", "42")
    assert "`send_email` failed 2 of its last 2 uses" in env.notes()[0] and "Gmail" in env.notes()[0]
    env.record_tool("send_email", "Email sent")
    env.record_tool("send_email", "Email sent")
    env.record_tool("send_email", "Email sent")
    assert not any("send_email" in n for n in env.notes())     # it recovered, so the warning goes away


def test_agent_tells_the_model_what_failed_on_this_machine(settings):
    llm = ScriptedLLM([tools(call("read_file", path="nope.txt")), tools(call("read_file", path="nope2.txt")),
                       tools(call("finish", answer="not found")), APPROVE])
    agent = Agent(llm, settings)
    agent.run("read my files")
    assert "`read_file` failed 2 of its last 2 uses" in agent._system_prompt("anything")


def test_alert_thresholds_adapt_to_this_machine(tmp_path, monkeypatch):
    s = settings_for(tmp_path)
    agent = Agent(ScriptedLLM([]), s)
    w = Watcher(agent, s, Display(), Voice(False))

    def snap(mem):
        return {"memory_percent": mem, "disk_percent": 50, "disk_free_gb": 100, "battery": None}

    import adam.tools.system as system
    readings = iter([snap(86), snap(87), snap(86), snap(97)])
    monkeypatch.setattr(system, "system_snapshot", lambda: next(readings))
    first = w._system_alerts()
    assert [e["alert"] for e in first] == ["memory"]           # unknown baseline: a high reading is reported once
    w.state.data["last_alert"].clear()
    assert w._system_alerts() == [] and w._system_alerts() == []   # 86-87% is normal here: no nagging
    assert [e["alert"] for e in w._system_alerts()] == ["memory"]  # 97% is a real jump (and above the hard limit)


def test_slow_tools_are_reported_to_the_model(tmp_path):
    env = EnvProfile(tmp_path)
    for secs in (12.0, 9.0, 11.0):
        env.record_tool("web_search", "results", secs)
    env.record_tool("get_time", "noon", 0.0)
    env.record_tool("get_time", "noon", 0.0)
    notes = " ".join(env.notes())
    assert "web_search" in notes and "slow here" in notes and "get_time" not in notes
