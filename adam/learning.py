"""Learning: how the agent improves from feedback and adapts to the machine it runs on.

Two small, explainable mechanisms (plain JSON files, no model training):

* Lessons (feedback loop). A lesson is a short, reusable rule such as "for weather goals, give the
  temperature in Celsius". Lessons come from three sources:
    - the user: a correction told to the agent (`save_lesson` tool) or `/bad <what was wrong>` in the REPL;
    - the reviewer: when a first answer was rejected and the retry was approved, the reviewer's
      objection becomes a lesson, so the same gap is avoided next time;
    - ratings: `/good` and `/bad` raise or lower the score of the lessons that were used in that run.
  Relevant lessons are put into the next system prompt. Lessons with a poor score fade out.

* Environment profile (adaptation). The agent records which tools succeed or fail on this
  machine (for example "Gmail SMTP is blocked here", "web search keeps failing") and a rolling baseline of
  normal CPU/RAM/disk levels. The prompt tells the model what works here, and watch mode alerts on
  a jump above this machine's normal level instead of one fixed threshold.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from .memory import _tokens, make_store

MAX_LESSONS = 60
DROP_BELOW = -2          # a lesson rated this badly is forgotten
SLOW_TOOL_SECONDS = 5.0  # a tool averaging longer than this is called out to the model
RECENT_OUTCOMES = 8      # how many recent results per tool the environment profile keeps
BASELINE_ALPHA = 0.1     # weight of each new reading in the rolling baseline


class Lessons:
    def __init__(self, data_dir: Path):
        self.store = make_store(data_dir, "lessons", {"lessons": []})

    @property
    def items(self) -> list[dict]:
        self.store.reload()  # the agent's save_lesson tool and the REPL share this file
        return self._all

    @property
    def _all(self) -> list[dict]:
        return self.store.data["lessons"]

    def add(self, text: str, source: str = "user") -> dict:
        """Save a lesson; a near-duplicate is reinforced instead of stored twice."""
        self.store.reload()
        text = " ".join(text.split())[:300]
        new = _tokens(text)
        for item in self._all:
            old = _tokens(item["text"])
            if new and old and len(new & old) / len(new | old) >= 0.6:
                item.update(text=text, score=item["score"] + 1, updated=_now())
                self.store.save()
                return item
        item = {"id": max((i["id"] for i in self._all), default=0) + 1, "text": text, "source": source,
                "score": 1, "uses": 0, "created": _now()}
        self._all.append(item)
        self.store.data["lessons"] = sorted(self._all, key=lambda i: (i["score"], i["id"]))[-MAX_LESSONS:]
        self.store.save()
        return item

    def relevant(self, goal: str, limit: int = 5) -> list[dict]:
        """Lessons to show the model for this goal: keyword matches first, then the user's newest general rules."""
        self.store.reload()
        q = _tokens(goal)
        scored = sorted(((len(q & _tokens(i["text"])), i["score"], i["id"], i) for i in self._all), reverse=True)
        picked = [i for overlap, _, _, i in scored if overlap > 0][:limit]
        for item in sorted(self._all, key=lambda i: -i["id"]):
            if len(picked) >= limit:
                break
            if item["source"] == "user" and item not in picked:
                picked.append(item)
        for item in picked:
            item["uses"] += 1
        if picked:
            self.store.save()
        return picked

    def rate(self, ids: list[int], delta: int) -> int:
        """Reinforce (+1) or weaken (-1) the lessons used in a run. Returns how many were forgotten."""
        self.store.reload()
        for item in self._all:
            if item["id"] in ids:
                item["score"] += delta
        before = len(self._all)
        self.store.data["lessons"] = [i for i in self._all if i["score"] > DROP_BELOW]
        self.store.save()
        return before - len(self._all)


def apply_feedback(lessons: Lessons, last_run: dict | None, good: bool, comment: str = "") -> str:
    """The user rated the last answer. Rate the lessons that were used, and learn from the comment."""
    if not last_run:
        return "Nothing to rate yet: give me a goal first."
    forgotten = lessons.rate(last_run["lessons"], 1 if good else -1)
    goal = last_run["goal"][:80]
    parts = ["Thanks, I'll keep doing what worked." if good else "Understood, I'll do better."]
    if comment:
        lessons.add(f'For goals like "{goal}": the user liked this: {comment}' if good
                    else f'For goals like "{goal}": {comment}', "user")
        parts.append("Saved as a lesson.")
    elif not good:
        parts.append("Tell me what was wrong with /bad <what to do differently> and I'll remember it.")
    if forgotten:
        parts.append(f"Dropped {forgotten} lesson(s) that kept leading me astray.")
    return " ".join(parts)


class EnvProfile:
    """What this machine is like: which tools work here, and its normal resource levels."""

    def __init__(self, data_dir: Path):
        self.store = make_store(data_dir, "environment", {"tools": {}, "baseline": {}})

    # ---- tools that work (or not) on this machine
    def record_tool(self, name: str, result: str, seconds: float | None = None) -> None:
        ok = not result.startswith("ERROR")
        entry = self.store.data["tools"].setdefault(name, {"recent": [], "last_error": ""})
        entry["recent"] = (entry["recent"] + [ok])[-RECENT_OUTCOMES:]
        if seconds is not None:  # how long this tool really takes on this machine and network
            avg = entry.get("avg_seconds")
            entry["avg_seconds"] = round(seconds if avg is None else avg + 0.3 * (seconds - avg), 2)
            entry["timed"] = entry.get("timed", 0) + 1
        if not ok:
            entry["last_error"] = result[:160]
        self.store.save()

    def notes(self) -> list[str]:
        out = []
        for name, e in sorted(self.store.data["tools"].items()):
            failed, total = e["recent"].count(False), len(e["recent"])
            if total >= 2 and failed / total >= 0.5:
                out.append(f"`{name}` failed {failed} of its last {total} uses on this machine "
                           f"(last error: {e['last_error']}). Expect trouble: try another approach early.")
        for name, e in sorted(self.store.data["tools"].items()):
            if e.get("timed", 0) >= 2 and e.get("avg_seconds", 0) >= SLOW_TOOL_SECONDS:
                out.append(f"`{name}` is slow here (about {e['avg_seconds']:.0f} s per call). The user wants quick answers: "
                           f"call it at most once or twice, never for things another tool or your own knowledge can answer, "
                           f"and issue independent calls together.")
        for metric, label in (("memory_percent", "memory"), ("disk_percent", "disk")):
            if metric in self.store.data["baseline"]:
                out.append(f"Normal {label} use on this machine is about {self.store.data['baseline'][metric]:.0f}%.")
        return out

    # ---- adaptive thresholds for watch mode
    def baseline(self, metric: str) -> float | None:
        return self.store.data["baseline"].get(metric)

    def is_elevated(self, metric: str, value: float, floor: float, margin: float, hard: float) -> bool:
        """True when `value` is a real problem for this machine: above `hard`, or above `floor` AND clearly
        higher than this machine's normal level (so a laptop that always sits at 86% RAM isn't nagged)."""
        base = self.baseline(metric)
        return value >= hard or (value >= floor and (base is None or value >= base + margin))

    def observe(self, metric: str, value: float) -> None:
        base = self.baseline(metric)
        self.store.data["baseline"][metric] = value if base is None else round(base + BASELINE_ALPHA * (value - base), 2)
        self.store.save()


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")
