from __future__ import annotations

from datetime import datetime, timedelta

from test_agent import APPROVE, ScriptedLLM, call, tools

from adam.agent import Agent
from adam.config import Settings
from adam.display import Display
from adam.memory import Reminders
from adam.voice import Voice
from adam.watch import Watcher


def make(tmp_path, replies):
    s = Settings(workspace=tmp_path / "ws", data_dir=tmp_path / "data", runs_dir=tmp_path / "runs")
    s.ensure_dirs()
    llm = ScriptedLLM(replies)
    agent = Agent(llm, s, Display(), interactive=False)
    return Watcher(agent, s, Display(), Voice(False)), s, llm


def test_new_inbox_file_triggers_autonomous_run_once(tmp_path):
    w, s, llm = make(tmp_path, [tools(call("read_file", path="inbox/notes.txt")),
                                tools(call("finish", answer="Summarised.")), APPROVE])
    (s.workspace / "inbox" / "notes.txt").write_text("Pay rent on Friday")
    events = [e for e in w.perceive() if e["kind"] == "new_file"]
    assert [e["path"] for e in events] == ["inbox/notes.txt"]
    w.handle(events[0])
    assert "[Autonomous trigger]" in llm.requests[0]["messages"][-1]["content"]
    assert "autonomous" in llm.requests[0]["messages"][0]["content"]
    assert "Pay rent" in llm.requests[1]["messages"][-1]["content"]
    # Same file is not processed twice.
    assert not [e for e in w.perceive() if e["kind"] == "new_file"]


def test_due_reminder_is_announced_without_llm(tmp_path):
    w, s, llm = make(tmp_path, [])
    Reminders(s.data_dir).add("stand-up call", datetime.now() - timedelta(seconds=5))
    events = [e for e in w.perceive() if e["kind"] == "reminder"]
    assert events[0]["text"] == "stand-up call"
    w.handle(events[0])
    assert llm.requests == []


def test_morning_briefing_fires_once_a_day_after_its_time(tmp_path):
    w, s, llm = make(tmp_path, [])
    s.briefing_time = "08:00"
    day = datetime(2026, 12, 2)
    assert w._briefing_due(day.replace(hour=7, minute=59)) == []
    assert w._briefing_due(day.replace(hour=9, minute=30)) == [{"kind": "briefing"}]  # laptop switched on late
    assert w._briefing_due(day.replace(hour=10)) == []                                 # only once that day
    assert w._briefing_due((day + timedelta(days=1)).replace(hour=8)) == [{"kind": "briefing"}]
    s.briefing_time = ""
    assert w._briefing_due((day + timedelta(days=2)).replace(hour=8)) == []            # can be switched off


def test_briefing_goal_reads_mail_and_never_sends(tmp_path):
    from adam.watch import briefing_goal

    goal = briefing_goal()
    assert "read_emails" in goal and "NEEDS A REPLY" in goal and "Never send" in goal
    assert datetime.now().strftime("%Y-%m-%d") in goal


def test_daily_briefing_is_claimed_once_per_day_across_modes(tmp_path):
    from adam.watch import claim_daily_briefing
    _, s, _ = make(tmp_path, [])
    day = datetime(2026, 12, 1, 9, 0)
    assert claim_daily_briefing(s, day) is True
    assert claim_daily_briefing(s, day + timedelta(hours=3)) is False
    assert claim_daily_briefing(s, day + timedelta(days=1)) is True
