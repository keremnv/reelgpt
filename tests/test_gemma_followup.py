import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.gemma.e02.build_permissions import OUTPUT, build
from experiments.gemma.followup.analyze import paired
from experiments.gemma.followup.prepare import MATRIX, longest_inputs
from experiments.gemma.followup.run import followup_selection, generate_set, synthetic_sequence


def test_followup_threshold_and_union_follow_the_frozen_order():
    rows = {
        "base": [{"id": "one", "cap_hit": True}, {"id": "two", "cap_hit": False}],
        "seed-42": [{"id": "two", "cap_hit": True}, {"id": "three", "cap_hit": True}],
    }
    prompt_order = ["three", "one", "two", "four"]
    assert followup_selection(prompt_order, rows, 3) == []
    assert followup_selection(prompt_order, rows, 2) == ["three", "one", "two"]


def test_memory_fixture_matches_lengths_and_masks_only_the_bos():
    tokenizer = SimpleNamespace(
        encode=lambda text, add_special_tokens: [12, 13],
        bos_token_id=2, eos_token_id=1, pad_token_id=0, all_special_ids=[0, 1, 2],
    )
    lengths = longest_inputs(json.loads(Path(MATRIX).read_text()))
    assert {name: r["sequence_tokens"] for name, r in lengths.items()} == {
        "A": 1410, "B": 1425, "C": 3172, "D": 4969,
    }
    ids, labels = synthetic_sequence(tokenizer, "sentences", 4969)
    assert len(ids) == len(labels) == 4969
    assert ids[:3] == [2, 12, 13] and ids[-1] == 1
    assert labels == [-100, *ids[1:]]
    assert 0 not in ids
    with pytest.raises(ValueError, match="Invalid non-corpus fixture"):
        synthetic_sequence(tokenizer, "sentences", 2)


def test_decode_metrics_exclude_batch_padding_but_include_eos(monkeypatch):
    from experiments.gemma.followup import run

    replies = [
        {"reply": "short", "reply_tokens": 1, "eos_terminated": True, "generated_token_ids": [7, 2, 0]},
        {"reply": "kept going", "reply_tokens": 3, "eos_terminated": False, "generated_token_ids": [7, 8, 9]},
    ]
    monkeypatch.setattr(run, "generate_batch_phase2", lambda *args, **kwargs: replies)
    monkeypatch.setattr(run.torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(run, "resolve_eos_ids", lambda *args: {2})
    monkeypatch.setattr(run, "sync_time", lambda: 1)
    monkeypatch.setattr(run, "memory", lambda: {})
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=2))
    tokenizer = SimpleNamespace(pad_token_id=0)
    rows = generate_set(model, tokenizer, {"first": "first prompt", "second": "second prompt"},
                        ["first", "second"], 3, 2, "neutral")["rows"]
    assert [(r["generated_tokens_excluding_batch_pad"], r["truncated"]) for r in rows] == [(2, False), (3, True)]
    matched = paired(rows, rows, ["first", "second"])
    assert matched["exact_prefixes"] == 2
    assert matched["long_eos_count"] == matched["long_cap_hits"] == 1
    with pytest.raises(ValueError, match="Prompt IDs or order differ"):
        paired(rows, rows[::-1], ["first", "second"])


def test_permissions_manifest_covers_every_archived_experience():
    manifest = build()
    assert manifest == json.loads(OUTPUT.read_text())
    assert manifest["counts"] == {"reviewed": 63, "eligible": 8, "excluded": 55}
    assert manifest["permission_gate"] == "blocked"
    assert not manifest["approved_for_e02_execution"]
    for row in manifest["records"]:
        assert bool(row["applicable_permission_evidence"]) == row["training_eligible"]
        assert bool(row["exclusion_reason"]) != row["training_eligible"]
