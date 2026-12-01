"""Run log: every LLM turn, tool call, approval and review is written as JSON lines,
plus a readable Markdown transcript of the same run. Useful for debugging,
evaluation, and for showing exactly how the agent reasoned."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any


class Trace:
    def __init__(self, runs_dir: Path, goal: str):
        runs_dir.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-z0-9]+", "-", goal.lower())[:40].strip("-") or "run"
        stem = f"{datetime.now():%Y%m%d-%H%M%S}-{slug}"
        self.jsonl = runs_dir / f"{stem}.jsonl"
        self.markdown = runs_dir / f"{stem}.md"
        self._md: list[str] = [f"# JARVIS run\n\n**Goal:** {goal}\n\n**Started:** {datetime.now():%Y-%m-%d %H:%M:%S}\n"]

    def log(self, event: str, **data: Any) -> None:
        rec = {"ts": datetime.now().isoformat(timespec="milliseconds"), "event": event, **data}
        with self.jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    def md(self, text: str) -> None:
        self._md.append(text)
        self.markdown.write_text("\n".join(self._md) + "\n", encoding="utf-8")
