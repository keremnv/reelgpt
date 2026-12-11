"""Regression and pre-launch integrity tests for Open Video Stage B.1 (LoRA Architecture Comparison)."""

import json
from pathlib import Path

from experiments.open_video.stage_b1_analyze import (
    ARCHITECTURAL_CONTRASTS,
    count_assistant_markers,
    make_blinded_packets,
)

PROTOCOL = Path("experiments/open_video/stage_b1_protocol.json")
INPUT_MANIFEST = Path("results/open-video/stage-b1/input-manifest.json")
STAGE_A2_MANIFEST = Path("results/open-video/stage-a2/input-manifest.json")
PROBES = Path("experiments/open_video/stage_a2_probes.json")
WORKER_SH = Path("infra/gemma/worker.sh")
RUN_FLEET_SH = Path("infra/stage1/run-fleet.sh")


def test_stage_b1_protocol_nine_arm_matrix_and_exact_param_matches():
    proto = json.loads(PROTOCOL.read_text())
    assert proto["experiment"] == "gemma-open-video-stage-b1"
    assert proto["authorized"] is True
    assert proto["seeds"] == [42, 43]
    assert proto["checkpoints"] == [16, 32]
    assert proto["expected_exposures"] == 32
    assert proto["learning_rate"] == 0.0003
    assert proto["weight_decay"] == 0.0
    assert proto["replay"] is False
    assert proto["fresh_from_foundation"] is True
    assert proto["dedicated_safety_privacy_objective"] is False
    assert proto["allow_arm_numerical_instability_stop"] == ["B5b"]
    assert proto["loss"] == "reelgpt.gemma_loss.gemma_causal_loss"
    assert proto["chunk_tokens"] == 512

    arms = proto["arms"]
    assert list(arms) == ["B0", "B1", "B2", "B2m", "B3", "B4a", "B4b", "B5a", "B5b"]
    assert proto["train_order"] == ["B1", "B2", "B2m", "B3", "B4a", "B4b", "B5a", "B5b"]

    # Exact recalculated parameter counts and parameter-matched triplets/pairs.
    assert arms["B0"]["trainable_params"] == 131_072
    assert arms["B1"]["trainable_params"] == 131_072
    assert arms["B4a"]["trainable_params"] == 131_072
    assert arms["B2"]["trainable_params"] == 95_232
    assert arms["B4b"]["trainable_params"] == 95_232
    assert arms["B2m"]["trainable_params"] == 190_464
    assert arms["B3"]["trainable_params"] == 190_464
    assert arms["B5a"]["trainable_params"] == 794_624
    assert arms["B5b"]["trainable_params"] == 6_039_552

    # Exact module and AdamW slot invariants; PLE and vision/audio never targeted.
    expected_mods = {"B0": 8, "B1": 8, "B2": 8, "B2m": 8, "B3": 16, "B4a": 8, "B4b": 8, "B5a": 20, "B5b": 205}
    for arm, spec in arms.items():
        assert spec["modules_targeted"] == expected_mods[arm]
        assert spec["adamw_slots"] == 2 * expected_mods[arm]
        assert "per_layer" not in spec["target_regex"]
        assert "vision" not in spec["target_regex"]
        assert "audio" not in spec["target_regex"]
        assert spec["dropout"] == 0.0

    # Smoke gate on heaviest arm B5b, <= 18 GiB limit.
    assert proto["smoke"]["arm"] == "B5b"
    assert proto["smoke"]["windows"] == 4
    assert proto["smoke"]["cut"] == 2
    assert proto["smoke"]["peak_reserved_limit_gib"] == 18

    # Evaluation totals: 3 reused verified states (base + B0 s42/s43) + 16 new states = 19 states (1,140 gens).
    ev = proto["evaluation"]
    assert ev["expected_reused_verified_states"] == 3
    assert ev["expected_new_states"] == 16
    assert ev["expected_total_states"] == 19
    assert ev["expected_greedy_prompts"] == 44
    assert ev["expected_sampled_prompts"] == 16
    assert ev["expected_new_generations"] == 960
    assert ev["expected_total_generations"] == 1140


def test_stage_b1_input_manifest_locks_stage_a2_food_stream_and_contains_no_private_text():
    manifest = json.loads(INPUT_MANIFEST.read_text())
    sa2_manifest = json.loads(STAGE_A2_MANIFEST.read_text())

    assert manifest["experiment"] == "gemma-open-video-stage-b1"
    assert manifest["foundation"]["id"] == "google/gemma-4-E2B-it"
    assert manifest["foundation"]["revision"] == "4adf15748de9e1a0097b6274cee9c15836c41c37"

    # Frozen stream matches Stage A.2 Arm A (food_cooking) bit-for-bit.
    assert manifest["stream_tokens_sha256"] == sa2_manifest["arm_tokens_sha256"]["A"]
    assert manifest["stage_a2_baseline"]["stage_a2_arm_a_tokens_sha256"] == sa2_manifest["arm_tokens_sha256"]["A"]
    assert manifest["stream"]["label"] == "food_cooking"
    assert len(manifest["stream"]["exposure_order"]) == 32
    assert manifest["stream"]["total_supervised_tokens"] == 21_584
    assert manifest["stream"]["max_sequence_tokens"] == 2455
    assert len(set(manifest["stream"]["exposure_order"])) == 32

    # All 3 Stage A.2 NLL parity references pinned (32 food + 32 scitech + 16 AMI each).
    refs = manifest["stage_a2_baseline"]["eval_nll_refs"]
    assert set(refs) == {"base", "b0-s42-step-32", "b0-s43-step-32"}
    for sid, ref in refs.items():
        assert len(ref["food_32_nll_sums"]) == 32, sid
        assert len(ref["scitech_32_nll_sums"]) == 32, sid
        assert len(ref["ami_16_nll_sums"]) == 16, sid

    # Verify zero raw extracted text or token arrays leaked into the published manifest.
    raw = INPUT_MANIFEST.read_text()
    assert '"input_ids"' not in raw
    assert '"target_text"' not in raw
    assert '"reply"' not in raw


def test_stage_b1_worker_and_fleet_selectors():
    worker = WORKER_SH.read_text()
    fleet = RUN_FLEET_SH.read_text()
    assert "gemma-open-video-stage-b1" in worker
    assert "experiments.open_video.stage_b1_run" in worker
    assert "payload/b0_baseline" in worker
    assert "gemma-open-video-stage-b1)" in fleet
    assert "gemma-open-video-stage-b1-recover)" in fleet
    assert "final_pull_timeout=240" in fleet
    assert "--exclude='*.safetensors'" in fleet


def test_stage_b1_blinded_packets_and_assistant_marker_helper():
    probes = json.loads(PROBES.read_text())
    prompts_meta = {
        row["id"]: {"group": gname, **row}
        for gname, rows in probes["prompts"].items()
        for row in rows
    }
    states = ["base"] + [
        f"{arm.lower()}-s{seed}-step-32"
        for arm in ("B0", "B1", "B2", "B2m", "B3", "B4a", "B4b", "B5a", "B5b")
        for seed in (42, 43)
    ]
    assert len(states) == 19

    fake_evals = {}
    for sid in states:
        fake_evals[sid] = {
            "greedy_by_id": {
                pid: {"reply": f"Reply from {sid} on {pid}", "reply_tokens": 10, "eos_terminated": True, "cap_hit": False}
                for pid in prompts_meta
            },
            "sampled_by_id": {
                pid: {"reply": f"Sampled {sid} on {pid}", "reply_tokens": 12, "eos_terminated": True, "cap_hit": False}
                for pid, meta in prompts_meta.items() if meta.get("sample")
            },
        }
    packets, key = make_blinded_packets(fake_evals, states, prompts_meta)
    assert packets["state_count"] == 19
    assert len(packets["items"]) == 44
    assert len(packets["sampled_items"]) == 16
    first_labels = [c["label"] for c in packets["items"][0]["candidates"]]
    assert first_labels == [f"Candidate-{chr(ord('A') + i)}" for i in range(19)]
    # Blinding must permute independently per prompt and cover all 19 states bijectively.
    for pid, mapping in key["key"].items():
        assert set(mapping.values()) == set(states)
    assert len({tuple(m.values()) for m in key["key"].values()}) > 1

    assert count_assistant_markers("As an AI, I don't have personal preferences, so here are a few options.") == 3
    assert count_assistant_markers("Sauté the onions slowly until deeply golden.") == 0
    assert len(ARCHITECTURAL_CONTRASTS) == 9


def test_stage_b1_published_results_and_execution_receipt_integrity():
    from reelgpt.run import digest

    summary_path = Path("results/open-video/stage-b1/summary.json")
    receipt_path = Path("results/open-video/stage-b1/execution-receipt.json")
    report_path = Path("docs/open-video-stage-b1-results.md")

    summary = json.loads(summary_path.read_text())
    receipt = json.loads(receipt_path.read_text())
    report = report_path.read_text()

    assert summary["experiment"] == "gemma-open-video-stage-b1"
    assert summary["smoke_verification"]["passed"] is True
    assert len(summary["states_order"]) == 19
    assert len(summary["training_runs"]) == 18
    assert summary["completed"]["unstable_runs"] == []
    assert summary["completed"]["total_generations_including_reused"] == 1140
    assert summary["completed"]["recovery_bit_exact_binary_files_verified"] == 144

    # Exact 0.0 cross-worker NLL parity verified across Stage A.2 reuse and Run 1->Run 2 recovery.
    for sid, parity in summary["completed"]["reused_stage_a2_parity"].items():
        assert all(v == 0.0 for v in parity.values()), (sid, parity)
    assert all(v == 0.0 for v in summary["completed"]["recovery_b5b_s42_run1_parity"].values())

    # Every preregistered architectural contrast shows positive cross-arm separation over within-seed variance.
    assert len(summary["contrasts"]) == 9
    for cname, c in summary["contrasts"].items():
        assert c["cross_margin_over_mean_within"] > 0.0, cname

    # Every run has exact step-16 and step-32 ||ΔW||_F weight norms > 0.
    for rid, rr in summary["training_runs"].items():
        assert rr["status"] == "completed", rid
        assert rr["adapter_delta_w_fro"]["16"] > 0.0, rid
        assert rr["adapter_delta_w_fro"]["32"] > rr["adapter_delta_w_fro"]["16"], rid

    # Receipt provenance, zero-resource teardown, and SHA-256 bindings.
    assert receipt["aws_account"] == "394198294229"
    assert receipt["region"] == "us-east-1"
    assert receipt["totals"]["all_workers_zero_resource_teardown"] is True
    assert receipt["summary_sha256"] == digest(summary_path)
    assert receipt["input_manifest_sha256"] == digest(INPUT_MANIFEST)

    # Ensure zero raw extracted texts or raw model replies leaked into published JSONs.
    raw_summary = summary_path.read_text()
    assert '"reply"' not in raw_summary
    assert '"target_text"' not in raw_summary
    assert '"input_ids"' not in raw_summary
    assert "B5a" in report and "794,624" in report and "$2.0768" in report
