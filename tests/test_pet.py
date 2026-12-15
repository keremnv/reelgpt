import json

import pytest

from experiments.gemma.validate import STATE_FILES
from reelgpt.pet import Pet, chat, read
from reelgpt.run import digest, write_json


class Fixture:
    """Small deterministic state to exercise persistence without Gemma weights."""
    def __init__(self, interrupt=None):
        self.interrupt = interrupt

    def encode(self, text):
        return list(text.encode())

    def load(self, checkpoint, training=False):
        self.values = read(checkpoint / "optimizer.pt") if checkpoint else []

    def check(self, step):
        assert len(self.values) == step

    def update(self, tokens, step):
        if self.interrupt == step:
            raise RuntimeError("interrupted")
        self.values.append(tokens)
        self.check(step)
        return 1.0

    def save(self, target, contract, step):
        target.mkdir()
        for name in STATE_FILES:
            write_json(target / name, self.values)
        write_json(target / "manifest.json", dict(contract=contract, next_ordinal=step,
                   files={name: digest(target / name) for name in STATE_FILES}))


def test_learning_restart_isolation_and_rollback(tmp_path):
    p = Pet(tmp_path, "Pip")
    q = Pet(tmp_path, "Milo")
    p.create()
    q.create()
    with pytest.raises(FileExistsError):
        p.create()
    with pytest.raises(ValueError):
        Pet(tmp_path, "../Pip")
    p.feed({"training_text": None})
    r = p.feed({"training_text": "A"}, "delivery")
    assert p.feed({"training_text": "A"}, "delivery") == r
    with pytest.raises(ValueError, match="different"):
        p.feed({"training_text": "B"}, "delivery")
    p.feed({"training_text": "B"})
    with pytest.raises(RuntimeError):
        p.learn(Fixture(interrupt=2))
    p = Pet(tmp_path, "Pip")
    assert p.status()["exposures"] == 1
    p.feed({"training_text": "C"})
    model = Fixture()
    assert p.learn(model) == 1
    assert model.values == [[65], [66]]
    assert p.status()["active"] == 0 and p.status()["pending"] == 1
    with pytest.raises(ValueError):
        p.select(1)
    p.select(1, promote=True)
    assert p.learn(Fixture()) == 2
    p.select(2, promote=True)
    p.select(0)
    assert p.status()["exposures"] == 3 and p.status()["textless"] == 1
    with pytest.raises(ValueError, match="restore"):
        p.learn(Fixture())
    p.select(2)
    with pytest.raises(ValueError, match="Nothing"):
        p.learn(Fixture())
    assert q.status()["exposures"] == 0
    assert read(p.checkpoint(p.state(), 2) / "optimizer.pt") == [[65], [66], [67]]


def test_tamper_and_segment_order(tmp_path):
    pet = Pet(tmp_path, "Fern")
    pet.create()
    pet.feed({"training_text": "a" * 2046 + "b"})
    model = Fixture()
    pet.learn(model)
    assert model.values == [[97] * 2046, [98]]
    assert pet.status()["exposures"] == 2
    (pet.checkpoint(pet.state(), 1) / "optimizer.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        pet.select(1, promote=True)
    assert pet.status()["active"] == 0


def test_ephemeral_chat_follows_promotion(tmp_path, monkeypatch):
    pet = Pet(tmp_path, "Fern")
    pet.create()
    pet.feed({"training_text": "A"})
    pet.learn(Fixture())
    inputs = iter(["hello", "again", "/reset", "fresh", "/quit"])
    lengths = []
    model = Fixture()

    def reply(messages, limit):
        lengths.append((len(messages), len(model.values)))
        if len(lengths) == 1:
            pet.select(1, promote=True)
        return "secret reply"

    model.reply = reply
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    chat(pet, model, None, None, 12)
    assert lengths == [(1, 0), (3, 1), (1, 1)]
    assert "secret" not in json.dumps(pet.state())


def test_cpu_head_gradient_matches_dense_reference():
    import torch
    from reelgpt.pet_gemma import FrozenCPUProjection

    torch.manual_seed(7)
    inputs = torch.randn(2, 3, 24, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(4101, 24, dtype=torch.bfloat16)
    logits = FrozenCPUProjection.apply(inputs, weight)
    assert torch.equal(logits, torch.nn.functional.linear(inputs, weight))
    gradient = torch.randn_like(logits)
    logits.backward(gradient)
    reference = (gradient.float() @ weight.float()).bfloat16()
    torch.testing.assert_close(inputs.grad, reference, atol=0.01, rtol=0.01)
    with pytest.raises(ValueError, match="frozen"):
        FrozenCPUProjection.apply(inputs, weight.requires_grad_())


def test_video_receipt_without_extraction_models(tmp_path):
    from argparse import Namespace
    import shutil
    import subprocess
    from reelgpt.pet import observation

    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("Video tools unavailable")
    clip = tmp_path / "pond.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "color=c=green:s=128x128:d=1", "-c:v", "mpeg4", str(clip)], check=True)
    args = Namespace(video=clip, caption=None, subtitles=None, asr=False, ocr=False)
    pet = Pet(tmp_path, "Pip")
    pet.create()
    assert pet.feed(observation(args))["status"] == "textless"
    args.caption = "A frog near the pond."
    receipt = pet.feed(observation(args))
    saved = read(pet.folder / receipt["file"])
    assert saved["training_text"] == args.caption
    assert saved["media"]["media_sha256"] == digest(clip)
    assert pet.status()["pending"] == 1
