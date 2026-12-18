"""Unit tests for the lexical matcher and the verification logic (no GPU/models needed).
Run:  python -m pytest tests -q
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from visionvoice.vocab import mentioned_objects, chair
from visionvoice import narrator as N


def test_multiword_blocks_head_noun():
    assert mentioned_objects("A boy eats a hot dog.") == {"person", "hot dog"}
    assert "dog" not in mentioned_objects("a teddy bear on a bed")
    assert mentioned_objects("a teddy bear on a bed") == {"teddy bear", "bed"}


def test_synonyms_and_plurals():
    assert mentioned_objects("Two puppies and a kitten near the sofa") == {"dog", "cat", "couch"}
    assert mentioned_objects("A man rides his bike past parked cars") == {"person", "bicycle", "car"}


def test_word_boundaries():
    assert mentioned_objects("The scattered catalog") == set()       # 'cat' inside words
    assert mentioned_objects("carpet and bushes") == set()


def test_chair_metric():
    r = chair("A dog chases a frisbee next to a cat.", ["dog", "frisbee", "person"])
    assert r["hallucinated"] == ["cat"] and r["n_mentioned"] == 3 and r["any_hall"] == 1
    assert abs(r["coverage"] - 2 / 3) < 1e-9


class FakeNarrator:
    """Returns scripted outputs so the repair loop can be tested deterministically."""
    def __init__(self, outputs):
        self.outputs, self.calls = list(outputs), []

    def generate(self, chats, **kw):
        self.calls.append(chats)
        return [self.outputs.pop(0) for _ in chats]


def test_verify_regenerates_then_accepts():
    fake = FakeNarrator(["A dog runs on the grass."])
    out, logs = N.verify_and_repair(fake, "story", ["a dog on grass"], [["dog"]],
                                    ["A dog and a cat run on the grass."])
    assert out == ["A dog runs on the grass."]
    assert logs[0]["retries"] == 1 and logs[0]["flagged"] == ["cat"]
    assert "cat" in fake.calls[0][0][1]["content"]        # exclusion was put in the prompt


def test_verify_prunes_after_retries():
    fake = FakeNarrator(["A cat sleeps. A dog barks.", "The dog sat. A cat watched."])
    out, logs = N.verify_and_repair(fake, "story", ["a dog"], [["dog"]],
                                    ["A cat and a dog."], max_retries=2)
    assert out == ["The dog sat."] and logs[0]["pruned"] == 1


def test_verify_noop_when_grounded():
    fake = FakeNarrator([])
    out, logs = N.verify_and_repair(fake, "describe", ["a man on a bench"], [["person", "bench"]],
                                    ["A man sits on a bench."])
    assert out == ["A man sits on a bench."] and logs[0]["retries"] == 0 and not fake.calls
