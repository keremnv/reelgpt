import pytest

from experiments.gemma.validate import STATE_FILES, negative_checks, train_examples, verify_checkpoint
from experiments.phase2.train_eval import build_phase2_training_example
from reelgpt.run import digest, write_json


class FixtureTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    bos_token_id = 2

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [3] * len(text.split())


def test_gemma_raw_example_uses_bos_and_eos_without_changing_phase2_defaults():
    tokenizer = FixtureTokenizer()
    example, = train_examples(tokenizer, {"fixture": ["A quiet morning"], "max_target_tokens": 4})
    assert example["input_ids"] == [2, 3, 3, 3, 1]
    assert example["labels"] == [-100, 3, 3, 3, 1]
    assert example["supervised_tokens"] == 4
    historical = build_phase2_training_example(
        tokenizer, objective="raw", target_text="A quiet morning", cue=None, system_message="",
    )
    assert historical["input_ids"] == [0, 3, 3, 3, 0]
    assert historical["labels"] == [-100, 3, 3, 3, 0]

    with pytest.raises(ValueError, match="exceeds"):
        train_examples(tokenizer, {"fixture": ["A quiet morning"], "max_target_tokens": 2})


def test_checkpoint_verification_fails_closed(tmp_path):
    checkpoint = tmp_path / "step-3"
    checkpoint.mkdir()
    for name in STATE_FILES:
        (checkpoint / name).write_text(name)
    contract = {"model_revision": "verified", "fixture_sha256": "fixed", "loss_path": "chunked", "chunk_tokens": 512}
    manifest = {
        "contract": contract, "next_ordinal": 3,
        "files": {name: digest(checkpoint / name) for name in STATE_FILES},
    }
    write_json(checkpoint / "manifest.json", manifest)
    assert verify_checkpoint(checkpoint, contract, 3) == manifest
    assert all(negative_checks(checkpoint, contract, 3).values())
    with pytest.raises(ValueError, match="cursor mismatch"):
        verify_checkpoint(checkpoint, {**contract, "loss_path": "reference"}, 3)
    with pytest.raises(ValueError, match="cursor mismatch"):
        verify_checkpoint(checkpoint, {**contract, "chunk_tokens": 128}, 3)
    with pytest.raises(ValueError, match="cursor mismatch"):
        verify_checkpoint(checkpoint, contract, 2)
    del manifest["files"]["rng.pt"]
    write_json(checkpoint / "manifest.json", manifest)
    with pytest.raises(ValueError, match="state file list mismatch"):
        verify_checkpoint(checkpoint, contract, 3)
