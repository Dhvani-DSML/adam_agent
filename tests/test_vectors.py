from __future__ import annotations

import shutil
import subprocess
import time

import pytest

from adam.memory import Memory
from adam.vectors import Embedder, cosine


class FakeEmbedder:
    """Maps words to a tiny concept space so 'meat-free' and 'vegetarian' land close together."""
    CONCEPTS = {"food": ("vegetarian", "meat", "dinner", "lunch", "restaurant", "eat"), "city": ("bharuch", "pune", "live", "city")}

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        out = []
        for t in texts:
            words = t.lower().split()
            out.append([float(sum(w in group for w in words)) for group in self.CONCEPTS.values()])
        return out


def test_cosine():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == 0.0
    assert cosine([0, 0], [1, 1]) == 0.0


def test_meaning_match_without_shared_words(tmp_path):
    m = Memory(tmp_path)
    m.remember("I eat only vegetarian food")
    m.remember("my city is Bharuch")
    assert m.search("lunch restaurant") == []            # keyword matching alone finds nothing
    m.embedder = FakeEmbedder()
    hits = m.search("lunch restaurant")
    assert [h["fact"] for h in hits] == ["I eat only vegetarian food"]
    assert m.embedder.calls == 2                         # the facts once, then the query
    m.search("lunch restaurant")
    assert m.embedder.calls == 2                         # vectors and the query are cached


def test_embedding_failure_falls_back_to_keywords(tmp_path):
    class Broken:
        def embed(self, texts):
            raise RuntimeError("quota")

    m = Memory(tmp_path)
    m.remember("I live in Bharuch")
    m.embedder = Broken()
    assert [h["fact"] for h in m.search("where do I live")] == ["I live in Bharuch"]
    assert m.embedder is None


def test_embedder_parses_openai_style_response():
    class Item:
        def __init__(self, v):
            self.embedding = v

    class Client:
        class embeddings:
            @staticmethod
            def create(model, input):
                return type("R", (), {"data": [Item([1, 2]) for _ in input]})()

    assert Embedder("", "k", "m", client=Client()).embed(["a", "b"]) == [[1, 2], [1, 2]]


@pytest.mark.skipif(not shutil.which("redis-server"), reason="redis-server not installed")
def test_vectors_are_stored_in_a_real_redis(tmp_path, monkeypatch):
    pytest.importorskip("redis")
    port = 6391
    proc = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--appendonly", "no"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(0.8)
        monkeypatch.setenv("ADAM_REDIS_URL", f"redis://localhost:{port}/0")
        monkeypatch.setenv("ADAM_REDIS_PREFIX", "adamtest")
        m = Memory(tmp_path)
        m.remember("I eat only vegetarian food")
        m.embedder = FakeEmbedder()
        assert m.search("lunch restaurant")
        again = Memory(tmp_path)                          # a new process sees the same vectors
        assert len(again.vectors.data) == 1
        assert not list(tmp_path.glob("vectors.json"))    # nothing was written to files
    finally:
        proc.terminate()
