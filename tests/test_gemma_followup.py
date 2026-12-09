import json
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments.gemma.e02.build_permissions import OUTPUT, build
from experiments.gemma.e02.classify_permissions import OUTPUT as CLASSIFICATION, classify
from experiments.gemma.followup.analyze import paired, terminal_cycles
from experiments.gemma.followup.prepare import MATRIX, PROTOCOL, longest_inputs
from experiments.gemma.followup.run import followup_selection, generate_set, synthetic_sequence


def test_followup_threshold_and_union_follow_the_frozen_order():
    rows = {
        "base": [{"id": "one", "cap_hit": True}, {"id": "two", "cap_hit": False}],
        "seed-42": [{"id": "two", "cap_hit": True}, {"id": "three", "cap_hit": True}],
    }
    prompt_order = ["three", "one", "two", "four"]
    assert followup_selection(prompt_order, rows, 3) == []
    assert followup_selection(prompt_order, rows, 2) == ["three", "one", "two"]
    spec = json.loads(PROTOCOL.read_text())["decode"]
    rows["seed-42"] = [{"id": "two", "cap_hit": False}]
    assert followup_selection(prompt_order, rows, spec["trigger_per_model"]) == ["one"]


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
    repeated = {"id": "loop", "reply_tokens": 12, "eos_terminated": True,
                "generated_token_ids": [4, 5, 6, 7] * 3 + [2, 0]}
    assert terminal_cycles([*rows, repeated]) == {"loop": 4}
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


def test_permission_classification_keeps_project_clearance_distinct_from_explicit_grants():
    audited = classify()
    assert audited == json.loads(CLASSIFICATION.read_text())
    assert len(audited["records"]) == 63
    scoped = [r for r in audited["records"] if r["prior_private_selected_text_training_clearance"]]
    assert len(scoped) == 8
    assert all(r["permitted_content_processing_in_existing_project_clearance"] for r in scoped)
    assert not any(r["explicit_model_training_permission_documented"] for r in audited["records"])
    assert sum(bool(r["exclusion_reason_for_original_review"]) for r in audited["records"]) == 55


def test_shape_check_requires_a_real_adamw_step_and_a_frozen_foundation(tmp_path, monkeypatch):
    from experiments.gemma.followup import run

    class TinyModel(torch.nn.Module):
        dtype = torch.bfloat16

        def __init__(self):
            super().__init__()
            self.base = torch.nn.Parameter(torch.tensor([2.0]), requires_grad=False)
            self.adapter = torch.nn.Module()
            self.adapter.lora_A = torch.nn.Linear(1, 1, bias=False)

        def forward(self, input_ids, labels, use_cache):
            if input_ids.shape[1] == 6:
                raise torch.OutOfMemoryError("fixture OOM")
            return SimpleNamespace(loss=(self.adapter.lora_A(self.base) - labels[0, -1]).square().sum())

    model = TinyModel()
    tokenizer = SimpleNamespace(
        encode=lambda text, add_special_tokens: [12, 13],
        bos_token_id=2, eos_token_id=1, pad_token_id=0, all_special_ids=[0, 1, 2],
    )
    lock = {"shapes": {"A": {"sequence_tokens": 5}, "B": {"sequence_tokens": 6}, "C": {"sequence_tokens": 7}},
            "foundation": {"revision": "test"}}
    spec = json.loads(PROTOCOL.read_text())["memory"]
    real_tensor = torch.tensor

    def cpu_tensor(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return real_tensor(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda enabled: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(run, "sync_time", count().__next__)
    monkeypatch.setattr(run, "memory", lambda: {"gpu_peak_reserved_bytes": 10})
    monkeypatch.setattr(run, "load_foundation", lambda *a: (model, 1.0))
    monkeypatch.setattr(run, "inject_adapter", lambda *a: (model, {}))
    monkeypatch.setattr(run, "check_trainables", lambda *a: ["adapter.lora_A.weight"])
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    run.memory_diagnostic(tmp_path, tokenizer, lock, spec, tmp_path, 100)
    result = json.loads((tmp_path / "shape-memory.json").read_text())
    assert result["foundation_unchanged"]
    assert not result["all_shape_gates_pass"]
    assert result["arm_results"]["A"]["update_verified"]
    assert result["arm_results"]["B"]["failed_phase"] == "forward"
    assert not result["arm_results"]["B"]["update_verified"]
    assert result["arm_results"]["C"]["optimizer_state"]["steps"] == [2]
