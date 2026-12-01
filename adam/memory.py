"""Long-term memory and reminders, stored as small JSON files in the data folder.

Two kinds of memory:
  * facts    - durable things about the user ("I'm vegetarian", "I live in Pune"),
               saved by the agent itself through the `remember` tool;
  * episodes - a one-line record of each finished goal, so ADAM knows what it
               did before ("Yesterday I planned your Goa trip, saved to notes/goa.md").

Retrieval is simple and explainable: keyword overlap between the new goal and each
fact, plus the most recent items. When an embedder is attached (see vectors.py),
facts are also matched by meaning with cosine similarity over embedding vectors.
"""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from .vectors import cosine, fact_key

SEMANTIC_THRESHOLD = 0.55  # cosine similarity above which a fact counts as related to the goal

STOPWORDS = {"a", "an", "the", "and", "or", "of", "to", "for", "in", "on", "at", "is", "are", "was", "be", "i", "me", "my", "you", "your",
             "it", "this", "that", "with", "what", "do", "does", "can", "please", "adam"}


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 1}


class JsonStore:
    def __init__(self, path: Path, default: Any):
        self.path = path
        self._lock = threading.Lock()
        self.data = default
        self.reload()

    def reload(self) -> None:
        """Re-read from disk: another process (e.g. the REPL vs. watch mode) may have changed the file."""
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)  # atomic: never leaves a half-written file


class RedisStore:
    """The same interface as JsonStore (`data`, `reload()`, `save()`), but kept in Redis.
    Switch on with ADAM_REDIS_URL, for example redis://localhost:6379/0. Needs `pip install redis`."""

    def __init__(self, url: str, key: str, default: Any):
        import redis  # optional dependency, imported only when Redis is actually used

        self._redis = redis.Redis.from_url(url, decode_responses=True, socket_connect_timeout=3)
        self._redis.ping()  # fail now (and fall back to files) rather than in the middle of a run
        self.key = key
        self.data = default
        self.reload()

    def reload(self) -> None:
        raw = self._redis.get(self.key)
        if raw is not None:
            self.data = json.loads(raw)

    def save(self) -> None:
        self._redis.set(self.key, json.dumps(self.data, ensure_ascii=False))


def make_store(data_dir: Path, name: str, default: Any) -> JsonStore | RedisStore:
    """Where ADAM keeps one piece of state: Redis if ADAM_REDIS_URL is set (and reachable), else a JSON file."""
    url = os.getenv("ADAM_REDIS_URL", "").strip()
    if url:
        try:
            return RedisStore(url, f"{os.getenv('ADAM_REDIS_PREFIX', 'adam')}:{name}", default)
        except Exception as exc:  # no `redis` package, server down, bad URL: never lose memory over it
            print(f"[memory] Redis unavailable ({type(exc).__name__}: {exc}); using JSON files in {data_dir} instead.")
    return JsonStore(data_dir / f"{name}.json", default)


class Memory:
    def __init__(self, data_dir: Path):
        self.store = make_store(data_dir, "memory", {"facts": [], "episodes": []})
        self.vectors = make_store(data_dir, "vectors", {})   # fact text hash -> embedding (Redis when configured)
        self.embedder = None                                 # set by the CLI when vector memory is on
        self._query_cache: dict[str, list[float]] = {}

    @property
    def facts(self) -> list[dict]:
        return self.store.data["facts"]

    @property
    def episodes(self) -> list[dict]:
        return self.store.data["episodes"]

    def remember(self, fact: str, category: str = "general") -> str:
        fact = fact.strip()
        new = _tokens(fact)
        for f in self.facts:  # update instead of duplicating near-identical / refined facts
            old = _tokens(f["fact"])
            if new and old and (new <= old or old <= new or len(new & old) / len(new | old) >= 0.75):
                f.update(fact=fact, category=category, updated=datetime.now().isoformat(timespec="seconds"))
                self.store.save()
                return f"Updated existing memory: {fact}"
        self.facts.append({"fact": fact, "category": category, "created": datetime.now().isoformat(timespec="seconds")})
        self.store.save()
        return f"Remembered: {fact}"

    def forget(self, text: str) -> str:
        words = _tokens(text)
        keep = [f for f in self.facts if not (words and words <= _tokens(f["fact"]))]
        removed = len(self.facts) - len(keep)
        self.store.data["facts"] = keep
        self.store.save()
        return f"Forgot {removed} memory item(s)."

    def search(self, query: str, limit: int = 8) -> list[dict]:
        q = _tokens(query)
        semantic = self._semantic_scores(query) if self.embedder else {}
        scored = []
        for i, f in enumerate(self.facts):
            overlap = len(q & _tokens(f["fact"] + " " + f.get("category", "")))
            sim = semantic.get(fact_key(f["fact"]), 0.0)
            score = overlap + (2 * sim if sim >= SEMANTIC_THRESHOLD else 0.0)
            scored.append((score, i, f))
        return [f for score, _, f in sorted(scored, key=lambda s: (-s[0], -s[1])) if score > 0][:limit]

    def _semantic_scores(self, query: str) -> dict[str, float]:
        """Cosine similarity of the query to every fact; {} (keyword matching only) if embeddings fail."""
        try:
            missing = [f["fact"] for f in self.facts if fact_key(f["fact"]) not in self.vectors.data]
            if missing:
                for text, vec in zip(missing, self.embedder.embed(missing)):
                    self.vectors.data[fact_key(text)] = vec
                self.vectors.save()
            if query not in self._query_cache:
                self._query_cache[query] = self.embedder.embed([query])[0]
            qv = self._query_cache[query]
            return {fact_key(f["fact"]): cosine(qv, self.vectors.data[fact_key(f["fact"])]) for f in self.facts
                    if fact_key(f["fact"]) in self.vectors.data}
        except Exception as exc:
            print(f"[memory] vector search unavailable ({type(exc).__name__}); using keyword matching.")
            self.embedder = None
            return {}

    def relevant(self, goal: str, limit: int = 10) -> list[str]:
        """Facts worth putting in the prompt for this goal: best keyword matches, then the newest ones."""
        picked = self.search(goal, limit)
        for f in reversed(self.facts):
            if len(picked) >= limit:
                break
            if f not in picked:
                picked.append(f)
        return [f["fact"] for f in picked]

    def add_episode(self, goal: str, outcome: str, steps: int) -> None:
        self.episodes.append({"when": datetime.now().isoformat(timespec="minutes"), "goal": goal[:200],
                              "outcome": outcome[:300], "steps": steps})
        self.store.data["episodes"] = self.episodes[-50:]
        self.store.save()

    def recent_episodes(self, n: int = 3) -> list[dict]:
        return self.episodes[-n:]


class Reminders:
    def __init__(self, data_dir: Path):
        self.store = make_store(data_dir, "reminders", [])

    def add(self, text: str, due: datetime) -> dict:
        self.store.reload()
        item = {"id": len(self.store.data) + 1, "text": text, "due": due.isoformat(timespec="minutes"), "done": False}
        self.store.data.append(item)
        self.store.save()
        return item

    def pending(self) -> list[dict]:
        self.store.reload()
        return [r for r in self.store.data if not r["done"]]

    def pop_due(self, now: datetime | None = None) -> list[dict]:
        now = now or datetime.now()
        due = [r for r in self.pending() if datetime.fromisoformat(r["due"]) <= now]
        for r in due:
            r["done"] = True
        if due:
            self.store.save()
        return due
