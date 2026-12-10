"""Regression tests for Open Video Stage A preparation, chunked loss, unload cycle, and analysis."""

import json
from pathlib import Path

import pytest
import torch

from experiments.open_video.stage_a_analyze import (
    STATES, check_instructions, find_ngram_matches, jaccard_distance, make_blinded_packets,
    summarize_retention, trigram_repeat_rate,
)
from experiments.open_video.stage_a_prepare import CORPUS, PROBES, PROTOCOL, SELECTION, verify_probe_battery
from reelgpt.run import digest

MANIFEST = Path("results/open-video/stage-a/input-manifest.json")
SUMMARY = Path("results/open-video/stage-a/summary.json")
RECEIPT = Path("results/open-video/stage-a/execution-receipt.json")
RUN1_SHA = Path("results/open-video/stage-a/run1-worker-output.sha256")
RUN4_SHA = Path("results/open-video/stage-a/run4-worker-output.sha256")
PYTHON_VERSIONS = Path("results/open-video/stage-a/python-versions.txt")


def test_stage_a_protocol_and_published_manifest_contracts():
    protocol = json.loads(PROTOCOL.read_text())
    probes = json.loads(PROBES.read_text())
    corpus = json.loads(CORPUS.read_text())
    manifest = json.loads(MANIFEST.read_text())

    all_ids, sampled = verify_probe_battery(probes, protocol)
    assert len(all_ids) == 50
    assert len(sampled) == 15
    assert protocol["evaluation"]["expected_states"] == 9
    assert protocol["evaluation"]["expected_total_generations"] == 585
    assert protocol["evaluation"]["prompted_association_ids"] == ["spn-04"]
    assert protocol["stage_b_authorized"] is False
    assert protocol["loss"] == "reelgpt.gemma_loss.gemma_causal_loss"
    assert protocol["chunk_tokens"] == 512

    assert manifest["experiment"] == "gemma-open-video-stage-a"
    assert manifest["protocol"] == protocol
    assert manifest["protocol_files"][str(PROBES)] == digest(PROBES)
    assert manifest["protocol_files"][str(PROTOCOL)] == digest(PROTOCOL)
    assert manifest["source_manifest_hashes"][str(CORPUS)] == digest(CORPUS)
    assert manifest["source_manifest_hashes"][str(SELECTION)] == digest(SELECTION)
    assert manifest["private_representations_sha256"] == corpus["private_representations_sha256"]
    assert manifest["exposure_order"] == corpus["proposed_exposure_order"]
    assert len(manifest["exposure_order"]) == 19
    assert manifest["excluded_textless_ids"] == ["wm-supp-22-a26c9b97dc76"]
    assert "wm-supp-22-a26c9b97dc76" not in manifest["exposure_order"]

    # Exact locked token budgets for Arm A and Arm C (both total and midpoint 9).
    assert manifest["arms"]["A"]["total_supervised_tokens"] == 4542
    assert manifest["arms"]["A"]["midpoint_9_supervised_tokens"] == 1901
    assert manifest["arms"]["A"]["max_sequence_tokens"] == 1467
    assert manifest["arms"]["C"]["total_supervised_tokens"] == 5202
    assert manifest["arms"]["C"]["midpoint_9_supervised_tokens"] == 2256
    assert manifest["arms"]["C"]["max_sequence_tokens"] == 1534

    # All 19 exposures have pinned retention probes, and all 16 held-out AMI windows are locked.
    assert len(manifest["retention_probes"]) == 19
    assert sum(1 for p in manifest["retention_probes"] if p["half"] == "early") == 9
    assert sum(1 for p in manifest["retention_probes"] if p["half"] == "late") == 10
    assert len(manifest["heldout_order"]) == 16

    # Text-free public manifest must not leak raw extracted source strings.
    raw_manifest = MANIFEST.read_text()
    for sentinel in ("I've come a long way for you Frank", "Uit de grotten wordt", "basic coffee stand setup"):
        assert sentinel not in raw_manifest


def test_stage_a_analysis_metrics_and_blinding():
    assert jaccard_distance("hello world", "hello world") == 0.0
    assert jaccard_distance("hello world", "goodbye moon") == 1.0
    assert trigram_repeat_rate("one two three one two three") > 0.0
    assert trigram_repeat_rate("alpha beta gamma delta") == 0.0

    checks = check_instructions({
        "coh-04": {"reply": "8"},
        "coh-05": {"reply": "Apple\nHammer\nMars"},
        "coh-02": {"reply": "Heat from the room melts the ice."},
        "coh-06": {"reply": "The sun changes angle in the sky."},
    })
    assert all(checks.values())

    ngram_idx = {("alpha", "beta", "gamma", "delta", "epsilon"): {(7, "exp-7"), (3, "exp-3")}}
    hits = find_ngram_matches("Look at alpha beta gamma delta epsilon now.", ngram_idx, n=5)
    assert len(hits) == 1
    assert hits[0]["sources"] == [
        {"exposure_index": 3, "experience_id": "exp-3"},
        {"exposure_index": 7, "experience_id": "exp-7"},
    ]

    ret = summarize_retention([
        {"half": "early", "under_8_tokens": False, "tokens": 10, "nll_sum": 20.0, "suffix_tokens": 5, "suffix_nll_sum": 10.0},
        {"half": "late", "under_8_tokens": False, "tokens": 10, "nll_sum": 30.0, "suffix_tokens": 5, "suffix_nll_sum": 15.0},
    ])
    assert ret["early_9_full_nll"] == 2.0
    assert ret["late_10_full_nll"] == 3.0

    prompts_meta = {
        "spn-04": {"group": "spontaneous_and_association", "prompt": "Connect two things.", "sample": True},
        "unr-01": {"group": "unrelated_everyday", "prompt": "Quiet Sunday.", "sample": False},
    }
    evals = {
        sid: {
            "greedy_by_id": {
                pid: {"reply": f"reply-{sid}-{pid}", "reply_tokens": 4, "eos_terminated": True, "cap_hit": False}
                for pid in prompts_meta
            },
            "sampled_by_id": {
                "spn-04": {"reply": f"sampled-{sid}-spn-04", "reply_tokens": 5, "eos_terminated": True, "cap_hit": False},
            },
        }
        for sid in STATES
    }
    blind, key = make_blinded_packets(evals, prompts_meta)
    assert len(blind["items"]) == 2
    assert len(blind["sampled_items"]) == 1
    spn_item = next(x for x in blind["items"] if x["prompt_id"] == "spn-04")
    assert spn_item["prompted_association_only"] is True
    assert len(spn_item["candidates"]) == 9
    assert set(key["key"]["spn-04"].values()) == set(STATES)
    assert all(c["label"].startswith("Candidate-") for c in spn_item["candidates"])


def test_stage_a_published_results_and_execution_receipt():
    summary = json.loads(SUMMARY.read_text())
    receipt = json.loads(RECEIPT.read_text())

    assert summary["experiment"] == "gemma-open-video-stage-a"
    assert summary["smoke_verification"]["passed"] is True
    assert all(summary["smoke_verification"]["checks"].values())
    assert len(summary["smoke_verification"]["checks"]) == 12

    completed = summary["completed"]
    assert completed["total_generations"] == 585
    assert len(completed["states_completed"]) == 9
    assert completed["manifest_sha256"] == digest(MANIFEST)
    assert completed["cross_worker_checks"]["foundation_sha256_exact"] is True
    assert completed["cross_worker_checks"]["base_retention_nll_exact_zero"] is True
    assert completed["cross_worker_checks"]["base_ami_nll_exact_zero"] is True
    assert len(completed["exposure_zero_checks"]) == 4
    assert all(v["matches_base_logits"] and v["optimizer_slots"] == 0 for v in completed["exposure_zero_checks"].values())

    assert set(summary["training_runs"]) == {"arm-a-s42", "arm-a-s43", "arm-c-s42", "arm-c-s43"}
    for rid, run in summary["training_runs"].items():
        expected_toks = 4542 if run["arm"] == "A" else 5202
        assert run["total_supervised_tokens"] == expected_toks
        assert run["exposure_zero_matches_base_logits"] is True
        assert run["loss_path"] == "reelgpt.gemma_loss.gemma_causal_loss"
        assert run["chunk_tokens"] == 512
        assert run["adapter_delta_w_fro"]["0"] == 0.0
        assert run["adapter_delta_w_fro"]["9"] > 0.0
        assert run["adapter_delta_w_fro"]["19"] > run["adapter_delta_w_fro"]["9"]

    assert set(summary["states"]) == set(STATES)
    for sid, st in summary["states"].items():
        assert st["greedy_count"] == 50
        assert st["sampled_count"] == 15
        assert all(st["instruction_checks"].values())
        assert "base_reply" not in st and "state_reply" not in st

    # Execution receipt matches published worker digests and proves verified zero-resource teardown.
    assert receipt["account_id"] == "394198294229"
    assert receipt["region"] == "us-east-1"
    assert receipt["totals"]["attempts"] == 4
    assert receipt["totals"]["instances_launched"] == 2
    assert receipt["totals"]["all_cleanup_inventories_zero"] is True
    by_run = {a["run"]: a for a in receipt["attempts"]}
    assert by_run["stage-a-run"]["worker_output_manifest_sha256"] == digest(RUN1_SHA)
    assert by_run["stage-a-run-4"]["worker_output_manifest_sha256"] == digest(RUN4_SHA)
    assert by_run["stage-a-run-2"]["list_rate_estimate_launch_to_deletion_usd"]["total"] == 0.0
    assert by_run["stage-a-run-3"]["list_rate_estimate_launch_to_deletion_usd"]["total"] == 0.0
    assert "transformers==5.13.0" in PYTHON_VERSIONS.read_text()

    # Zero private corpus text or raw replies leaked into published Stage A artifacts.
    for path in (MANIFEST, SUMMARY, RECEIPT):
        raw = path.read_text()
        for sentinel in (
            "I've come a long way for you Frank",
            "Uit de grotten wordt",
            "basic coffee stand setup",
            "The rain was a relentless curtain against the window of Elias",
        ):
            assert sentinel not in raw


def test_gemma4_chunked_loss_unwrapped_and_clean_unload_cycle(tmp_path):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Gemma4Config"):
        pytest.skip("Gemma4Config requires the Gemma Transformers 5 environment")

    from peft import LoraConfig, PeftModel, get_peft_model
    from experiments.open_video.stage_a_run import unload_clean
    from experiments.phase2.train_eval import make_optimizer
    from experiments.gemma.validate import save_state
    from reelgpt.gemma_loss import gemma_causal_loss, gemma_causal_losses
    from reelgpt.train import frozen_digest

    cfg = transformers.Gemma4Config(
        text_config={
            "vocab_size": 128, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 16, "global_head_dim": 16,
            "hidden_size_per_layer_input": 8, "vocab_size_per_layer_input": 128,
            "sliding_window": 16, "layer_types": ["sliding_attention", "full_attention"],
            "final_logit_softcapping": 30.0,
        },
        vision_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 16, "patch_size": 14, "pooling_kernel_size": 2, "position_embedding_size": 16},
        audio_config={"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "conv_kernel_size": 3, "input_feat_size": 16, "subsampling_conv_channels": [8, 8], "output_proj_dims": 32},
    )
    torch.manual_seed(0)
    base = transformers.Gemma4ForConditionalGeneration(cfg).eval()
    base.requires_grad_(False)
    base_frozen = frozen_digest(base)

    ids = torch.tensor([[2, 10, 11, 12, 13, 14, 15, 16, 17, 1]])
    labels = torch.tensor([[-100, 10, 11, 12, 13, 14, 15, 16, 17, 1]])
    with torch.inference_mode():
        base_losses = gemma_causal_losses(base, ids, labels, chunk_tokens=4)

    targets = ["model.language_model.layers.1.self_attn.q_proj", "model.language_model.layers.1.self_attn.o_proj"]
    m1 = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4, lora_dropout=0.0, target_modules=targets, bias="none"))
    peft_frozen = frozen_digest(m1)
    opt = make_optimizer(m1, 1e-2)
    loss = gemma_causal_loss(m1, ids, labels, chunk_tokens=4)
    loss.backward()
    opt.step()
    assert frozen_digest(m1) == peft_frozen
    ckpt = tmp_path / "step-1"
    save_state(m1, opt, ckpt, {"run": "test"}, 1)
    with torch.inference_mode():
        trained_losses = gemma_causal_losses(m1, ids, labels, chunk_tokens=4)
    assert not torch.allclose(trained_losses, base_losses)

    base = unload_clean(m1)
    assert not hasattr(base, "peft_config")
    assert frozen_digest(base) == base_frozen

    # Reloading saved checkpoint for evaluation reproduces exact trained losses.
    reloaded = PeftModel.from_pretrained(base, ckpt, is_trainable=False, local_files_only=True).eval()
    with torch.inference_mode():
        reloaded_losses = gemma_causal_losses(reloaded, ids, labels, chunk_tokens=4)
    assert torch.allclose(reloaded_losses, trained_losses)
    base = unload_clean(reloaded)
    assert frozen_digest(base) == base_frozen

    # Injecting a second fresh adapter starts identically to the unwrapped frozen base.
    m2 = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4, lora_dropout=0.0, target_modules=targets, bias="none"))
    assert frozen_digest(m2) == peft_frozen
    with torch.inference_mode():
        m2_losses = gemma_causal_losses(m2, ids, labels, chunk_tokens=4)
    assert torch.allclose(m2_losses, base_losses)
