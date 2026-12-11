"""Regression tests for Open Video Stage A.1 corpus matching, continuation, and analysis."""

import json
from pathlib import Path

import pytest
import torch

from experiments.open_video.stage_a1_analyze import (
    make_blinded_packets, ordered_states, summarize_segmented_retention,
)
from experiments.open_video.stage_a1_corpus import (
    classify_video_register, deterministic_checkpoints, ks_statistic, split_sentences,
    validate_control_candidate,
)
from experiments.open_video.stage_a1_prepare import (
    CONTROL_AUDIT, CONTROL_CORPUS, MATCHING_REPORT, PROTOCOL, STAGE_A_MANIFEST, VIDEO_CORPUS,
    VIDEO_SELECTION,
)
from experiments.open_video.stage_a_prepare import PROBES, verify_probe_battery
from reelgpt.run import digest

MANIFEST = Path("results/open-video/stage-a1/input-manifest.json")
SUMMARY = Path("results/open-video/stage-a1/summary.json")
RECEIPT = Path("results/open-video/stage-a1/execution-receipt.json")
WORKER_SHA = Path("results/open-video/stage-a1/worker-output.sha256")
PYTHON_VERSIONS = Path("results/open-video/stage-a1/python-versions.txt")


def test_stage_a1_protocol_corpora_and_manifest_contracts():
    protocol = json.loads(PROTOCOL.read_text())
    probes = json.loads(PROBES.read_text())
    v_corpus = json.loads(VIDEO_CORPUS.read_text())
    c_corpus = json.loads(CONTROL_CORPUS.read_text())
    matching = json.loads(MATCHING_REPORT.read_text())
    manifest = json.loads(MANIFEST.read_text())
    sa_manifest = json.loads(STAGE_A_MANIFEST.read_text())

    all_ids, sampled = verify_probe_battery(probes, protocol)
    assert len(all_ids) == 50 and len(sampled) == 15
    assert protocol["experiment"] == "gemma-open-video-stage-a1"
    assert protocol["checkpoints"] == [19, 40, 70]
    assert protocol["expected_exposures"] == 70
    assert protocol["replay"] is False
    assert protocol["stage_b_authorized"] is False
    assert protocol["loss"] == "reelgpt.gemma_loss.gemma_causal_loss"
    assert protocol["chunk_tokens"] == 512

    # Immutable Stage A prefix preserved exactly in Arm V.
    assert v_corpus["exposure_order"][:19] == sa_manifest["exposure_order"]
    assert manifest["stage_a_parent"]["parent_arm_a_tokens_sha256"] == sa_manifest["arm_tokens_sha256"]["A"]
    assert manifest["stage_a_parent"]["parent_manifest_sha256"] == digest(STAGE_A_MANIFEST)

    # Control matching invariants: 70 distinct non-video docs, 70/70 language, tight cumulative token parity.
    assert c_corpus["total_experiences"] == 70
    assert c_corpus["unique_parent_documents"] == 70
    assert matching["exact_pair_match_rates"]["primary_language_matched"] == 70
    assert matching["checkpoints"]["19"]["token_diff"] == 0
    assert matching["checkpoints"]["40"]["token_diff"] == 0
    assert abs(matching["checkpoints"]["70"]["relative_diff_pct"]) < 1.0

    # Manifest file lock checks and retention probe counts.
    assert manifest["protocol"] == protocol
    assert manifest["protocol_files"][str(PROTOCOL)] == digest(PROTOCOL)
    assert manifest["protocol_files"][str(PROBES)] == digest(PROBES)
    for src in (VIDEO_CORPUS, VIDEO_SELECTION, CONTROL_CORPUS, CONTROL_AUDIT, MATCHING_REPORT):
        assert manifest["source_manifest_hashes"][str(src)] == digest(src)
    assert len(manifest["video_retention_probes"]) == 70
    assert len(manifest["control_retention_probes"]) == 70
    assert len(manifest["heldout_order"]) == 16

    # Text-free public artifacts must never leak private extracted text or control prose.
    for path in (MANIFEST, VIDEO_CORPUS, VIDEO_SELECTION, CONTROL_CORPUS, CONTROL_AUDIT, MATCHING_REPORT):
        raw = path.read_text()
        for sentinel in (
            "I've come a long way for you Frank",
            "Hi there, this is Viano back with another D3 tutorial",
            "Hello, I'm Terry Fisher. This is the introduction",
            "Ze heeft eenige verleiders de trappen afgeworpen",
            "The diet should be gradually increased by the addition",
        ):
            assert sentinel not in raw


def test_stage_a1_published_results_and_execution_receipt():
    summary = json.loads(SUMMARY.read_text())
    receipt = json.loads(RECEIPT.read_text())

    assert summary["experiment"] == "gemma-open-video-stage-a1"
    assert summary["checkpoints"] == [19, 40, 70]
    assert len(summary["states_order"]) == 13
    assert summary["smoke_verification"]["passed"] is True
    assert all(summary["smoke_verification"]["checks"].values())
    assert len(summary["smoke_verification"]["checks"]) == 14

    completed = summary["completed"]
    assert completed["manifest_sha256"] == digest(MANIFEST)
    assert completed["total_combined_states"] == 13
    assert completed["total_combined_generations"] == 845
    assert completed["new_generations"] == 650
    for sid in ("base", "arm-v-s42-step-19", "arm-v-s43-step-19"):
        assert completed["stage_a_parity_checks"][sid]["exact_zero"] is True
    assert len(completed["exposure_zero_checks"]) == 2
    assert all(v["matches_base_logits"] and v["optimizer_slots"] == 0 for v in completed["exposure_zero_checks"].values())

    assert set(summary["training_runs"]) == {"arm-v-s42", "arm-v-s43", "arm-t-s42", "arm-t-s43"}
    for rid, run in summary["training_runs"].items():
        assert run["loss_path"] == "reelgpt.gemma_loss.gemma_causal_loss"
        assert run["chunk_tokens"] == 512
        assert run["continued_from_stage_a"] is (run["arm"] == "V")
        assert run["cumulative_supervised_tokens"] == (32349 if run["arm"] == "V" else 32247)
        dw = run["adapter_delta_w_fro"]
        assert dw["0"] == 0.0 and dw["19"] > 0.0 and dw["40"] > dw["19"] and dw["70"] > dw["40"]

    for sid, st in summary["states"].items():
        assert st["greedy_count"] == 50
        assert st["sampled_count"] == 15
        assert all(st["instruction_checks"].values())
        assert "base_reply" not in st and "state_reply" not in st

    # Execution receipt matches published digests and verifies zero-resource teardown.
    assert receipt["account_id"] == "394198294229"
    assert receipt["region"] == "us-east-1"
    assert receipt["manifest_sha256"] == digest(MANIFEST)
    assert receipt["worker_output_manifest_sha256"] == digest(WORKER_SHA)
    assert receipt["python_versions_sha256"] == digest(PYTHON_VERSIONS)
    assert receipt["totals"]["attempts"] == 1
    assert receipt["totals"]["instances_launched"] == 1
    assert receipt["totals"]["all_cleanup_inventories_zero"] is True
    assert receipt["totals"]["independent_post_teardown_aws_check_zero"] is True
    assert "transformers==5.13.0" in PYTHON_VERSIONS.read_text()

    # Zero private corpus text or raw replies leaked into published Stage A.1 summary/receipt.
    for path in (SUMMARY, RECEIPT):
        raw = path.read_text()
        for sentinel in (
            "I've come a long way for you Frank",
            "Hi there, this is Viano back with another D3 tutorial",
            "The rain was a relentless curtain against the window of Elias",
            "Ze heeft eenige verleiders de trappen afgeworpen",
        ):
            assert sentinel not in raw


def test_stage_a1_control_validation_and_helpers():
    assert deterministic_checkpoints(70) == [19, 40, 70]
    assert deterministic_checkpoints(65) == [19, 40, 65]
    assert deterministic_checkpoints(55) == [19, 37, 55]
    with pytest.raises(ValueError):
        deterministic_checkpoints(19)

    assert ks_statistic([10, 20, 30], [10, 20, 30]) == 0.0
    assert ks_statistic([10, 20], [100, 200]) == 1.0

    # Negative control rejection of NC/ND, video transcripts, and missing provenance.
    good = {
        "source_family": "PLOS Open Access",
        "title": "Marine Microbial Dynamics",
        "url": "https://doi.org/10.1371/journal.pone.0000001",
        "author": "A. Researcher",
        "licence": "CC BY 4.0",
        "licence_url": "https://creativecommons.org/licenses/by/4.0/",
        "rights_evidence": "PLOS CC BY 4.0 open-access written article.",
        "text": " ".join(["science"] * 60),
    }
    assert validate_control_candidate(good) == (True, "eligible")
    assert validate_control_candidate({**good, "licence": "CC BY-NC 4.0"})[0] is False
    assert validate_control_candidate({**good, "licence": "CC BY-ND 4.0"})[0] is False
    assert validate_control_candidate({**good, "title": "YouTube video transcript of talk"})[0] is False
    assert validate_control_candidate({**good, "source_family": "AMI Meeting Corpus"})[0] is False
    assert validate_control_candidate({**good, "url": ""})[0] is False

    # Sentence splitting preserves exact character offsets and skips wiki headings.
    sample = "== History ==\n\nFirst complete sentence here. Second sentence follows!\n\nThird paragraph ends cleanly."
    sents = split_sentences(sample)
    assert len(sents) == 3
    for start, end, text in sents:
        assert sample[start:end] == text

    assert classify_video_register("practical", " ".join(["stir"] * 40), ["speech"]) == "instructional"
    assert classify_video_register("animation", "Once upon a time in a forest.", ["caption"]) == "narrative"


def test_stage_a1_blinding_and_segmented_retention():
    states = ordered_states([19, 40, 70], [42, 43])
    assert len(states) == 13
    assert states[0] == "base"
    assert "arm-v-s42-step-19" in states and "arm-t-s43-step-70" in states

    ret = summarize_segmented_retention([
        {"segment": "prefix_1_19", "under_8_tokens": False, "tokens": 10, "nll_sum": 20.0, "suffix_tokens": 5, "suffix_nll_sum": 10.0},
        {"segment": "mid_20_40", "under_8_tokens": False, "tokens": 10, "nll_sum": 30.0, "suffix_tokens": 5, "suffix_nll_sum": 15.0},
        {"segment": "late_41_70", "under_8_tokens": False, "tokens": 10, "nll_sum": 40.0, "suffix_tokens": 5, "suffix_nll_sum": 20.0},
    ], [19, 40, 70])
    assert ret["prefix_1_19_full_nll"] == 2.0
    assert ret["mid_20_40_full_nll"] == 3.0
    assert ret["late_41_70_full_nll"] == 4.0
    assert ret["all_full_nll"] == 3.0

    prompts_meta = {
        "spn-04": {"group": "spontaneous_and_association", "prompt": "Connect two things.", "sample": True},
        "unr-01": {"group": "unrelated_everyday", "prompt": "Quiet Sunday.", "sample": False},
    }
    evals = {
        sid: {
            "greedy_by_id": {
                pid: {"reply": f"r-{sid}-{pid}", "reply_tokens": 4, "eos_terminated": True, "cap_hit": False}
                for pid in prompts_meta
            },
            "sampled_by_id": {
                "spn-04": {"reply": f"s-{sid}-spn-04", "reply_tokens": 5, "eos_terminated": True, "cap_hit": False},
            },
        }
        for sid in states
    }
    blind, key = make_blinded_packets(evals, states, prompts_meta)
    assert blind["state_count"] == 13
    assert len(blind["items"]) == 2
    assert len(blind["sampled_items"]) == 1
    spn = next(x for x in blind["items"] if x["prompt_id"] == "spn-04")
    assert spn["prompted_association_only"] is True
    assert len(spn["candidates"]) == 13
    assert set(key["key"]["spn-04"].values()) == set(states)


def test_gemma4_stage_a1_exact_checkpoint_continuation_cycle(tmp_path):
    """Verify exact sequential continuation (adapter + AdamW moments + RNG) across a checkpoint boundary."""
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Gemma4Config"):
        pytest.skip("Gemma4Config requires the Gemma Transformers 5 environment")

    from peft import LoraConfig, PeftModel, get_peft_model
    from experiments.gemma.validate import adapter_digest, optimizer_snapshot, save_state, verify_checkpoint
    from experiments.open_video.stage_a_run import unload_clean
    from experiments.phase2.train_eval import make_optimizer
    from reelgpt.gemma_loss import gemma_causal_loss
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

    seqs = [
        (torch.tensor([[2, 10, 11, 12, 13, 14, 1]]), torch.tensor([[-100, 10, 11, 12, 13, 14, 1]])),
        (torch.tensor([[2, 20, 21, 22, 23, 24, 1]]), torch.tensor([[-100, 20, 21, 22, 23, 24, 1]])),
        (torch.tensor([[2, 30, 31, 32, 33, 34, 1]]), torch.tensor([[-100, 30, 31, 32, 33, 34, 1]])),
    ]
    targets = ["model.language_model.layers.1.self_attn.q_proj", "model.language_model.layers.1.self_attn.o_proj"]

    # Reference continuous 3-step run.
    torch.manual_seed(42)
    m_ref = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4, lora_dropout=0.0, target_modules=targets, bias="none"))
    opt_ref = make_optimizer(m_ref, 3e-4)
    ref_losses = []
    ckpt = tmp_path / "step-1"
    contract = {"experiment": "stage-a1-unit", "step_parent": 0}
    for i, (ids, labels) in enumerate(seqs, 1):
        opt_ref.zero_grad(set_to_none=True)
        loss = gemma_causal_loss(m_ref, ids, labels, chunk_tokens=4)
        loss.backward()
        opt_ref.step()
        ref_losses.append(loss.item())
        if i == 1:
            save_state(m_ref, opt_ref, ckpt, contract, 1)
    ref_adapter = adapter_digest(m_ref)
    ref_opt = optimizer_snapshot(m_ref, opt_ref)
    del opt_ref
    base = unload_clean(m_ref)
    assert frozen_digest(base) == base_frozen

    # Resumed continuation from step-1 across steps 2..3 must match bit-for-bit.
    verify_checkpoint(ckpt, contract, 1)
    m_res = PeftModel.from_pretrained(base, ckpt, is_trainable=True, local_files_only=True)
    opt_res = make_optimizer(m_res, 3e-4)
    opt_res.load_state_dict(torch.load(ckpt / "optimizer.pt", map_location="cpu", weights_only=True))
    rng = torch.load(ckpt / "rng.pt", map_location="cpu", weights_only=True)
    torch.set_rng_state(rng["cpu"])
    res_losses = []
    for ids, labels in seqs[1:]:
        opt_res.zero_grad(set_to_none=True)
        loss = gemma_causal_loss(m_res, ids, labels, chunk_tokens=4)
        loss.backward()
        opt_res.step()
        res_losses.append(loss.item())
    assert res_losses == ref_losses[1:]
    assert adapter_digest(m_res) == ref_adapter
    assert optimizer_snapshot(m_res, opt_res) == ref_opt
    del opt_res
    base = unload_clean(m_res)
    assert frozen_digest(base) == base_frozen
