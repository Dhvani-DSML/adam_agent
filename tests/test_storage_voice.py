"""Redis as an optional memory backend, and the voice queue that lets ADAM speak while it is still writing."""

from __future__ import annotations

import sys
import types

from adam.learning import Lessons
from adam.memory import JsonStore, Memory, RedisStore, Reminders
from adam.voice import Voice


class FakeRedis:
    """Just enough of redis.Redis for the stores: ping/get/set on an in-memory dict shared like a server."""

    server: dict = {}

    @classmethod
    def from_url(cls, url, **kwargs):
        if "down" in url:
            raise ConnectionError("connection refused")
        return cls()

    def ping(self):
        return True

    def get(self, key):
        return self.server.get(key)

    def set(self, key, value):
        self.server[key] = value


def install_fake_redis(monkeypatch):
    FakeRedis.server = {}
    monkeypatch.setitem(sys.modules, "redis", types.SimpleNamespace(Redis=FakeRedis))


def test_memory_lives_in_redis_when_configured(tmp_path, monkeypatch):
    install_fake_redis(monkeypatch)
    monkeypatch.setenv("ADAM_REDIS_URL", "redis://localhost:6379/0")
    Memory(tmp_path).remember("User is vegetarian")
    Lessons(tmp_path).add("Give temperatures in Celsius")
    assert set(FakeRedis.server) == {"adam:memory", "adam:lessons"}      # nothing written to disk
    assert not list(tmp_path.glob("*.json"))
    assert Memory(tmp_path).facts[0]["fact"] == "User is vegetarian"      # a new process sees the same memory
    assert isinstance(Reminders(tmp_path).store, RedisStore)


def test_falls_back_to_files_when_redis_is_unreachable_or_missing(tmp_path, monkeypatch, capsys):
    install_fake_redis(monkeypatch)
    monkeypatch.setenv("ADAM_REDIS_URL", "redis://down:6379/0")
    memory = Memory(tmp_path)
    memory.remember("User lives in Pune")
    assert isinstance(memory.store, JsonStore) and (tmp_path / "memory.json").exists()
    assert "Redis unavailable" in capsys.readouterr().out
    monkeypatch.setitem(sys.modules, "redis", None)                      # package not installed
    monkeypatch.setenv("ADAM_REDIS_URL", "redis://localhost:6379/0")
    assert Memory(tmp_path).facts[0]["fact"] == "User lives in Pune"


def test_voice_queue_keeps_order_and_wait_blocks_until_spoken():
    voice, spoken = Voice(False), []
    voice._tts = "fake"
    voice._say_now = spoken.append
    for text in ("First sentence.", "Second one.", "Third."):
        voice.say_async(text)
    voice.wait()
    assert " ".join(spoken) == "First sentence. Second one. Third."       # batched or not, order and content are kept
    voice.deliver("ignored: already spoken live", already_spoken=True)
    assert " ".join(spoken) == "First sentence. Second one. Third."
    voice.deliver("Spoken now.", already_spoken=False)
    assert spoken[-1] == "Spoken now."


def test_interrupting_drops_the_rest_of_the_reply_and_allows_the_next_one():
    voice, spoken = Voice(False), []
    voice._tts = "fake"
    voice._say_now = spoken.append
    voice.stop()                       # you pressed a key
    voice.say_async("Never spoken.")   # the rest of the interrupted reply is ignored
    voice.wait()
    assert spoken == []
    voice.say_async("Next answer.")    # a new reply is spoken normally again
    voice.wait()
    assert spoken == ["Next answer."]
