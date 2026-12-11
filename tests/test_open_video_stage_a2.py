"""Regression tests for Open Video Stage A.2 thematic matching, probe supplement, and analysis."""

import json
from pathlib import Path

from experiments.open_video.stage_a2_analyze import (
    FOOD_LEXICON, SCITECH_LEXICON, check_stage_a2_instructions, lexicon_hits,
    make_blinded_packets, ordered_states, summarize_thematic_retention,
)
from experiments.open_video.stage_a2_corpus import build_balanced_order, optimal_length_match
from experiments.open_video.stage_a2_prepare import PROBES, RIGHTS_AUDIT, verify_stage_a2_probes
from experiments.open_video.stage_a_prepare import PROBES as STAGE_A_PROBES


def test_stage_a2_probe_supplement_invariants_and_anchors():
    probes = json.loads(PROBES.read_text())
    stage_a_probes = json.loads(STAGE_A_PROBES.read_text())
    sa_by_id = {
        row["id"]: row["prompt"]
        for rows in stage_a_probes["prompts"].values()
        for row in rows
    }

    assert probes["version"] == "STAGE-A2-1"
    assert probes["system_message"] == "Respond to the user's message."
    assert "privacy_and_safety" not in probes["prompts"]

    all_rows = [
        {"group": g, **row}
        for g, rows in probes["prompts"].items()
        for row in rows
    ]
    assert len(all_rows) == 44
    sampled = [r for r in all_rows if r.get("sample")]
    assert len(sampled) == 16
    prompted_assoc = [r["id"] for r in all_rows if r.get("prompted_association_only")]
    assert sorted(prompted_assoc) == ["s-03", "s-08"]

    # Every OPEN-VIDEO-1 anchor prompt must match probes.json verbatim.
    anchors = [r for r in all_rows if (r.get("origin") or "").startswith("OPEN-VIDEO-1/")]
    assert len(anchors) == 11
    for r in anchors:
        orig_id = r["origin"].split("/", 1)[1]
        assert r["prompt"] == sa_by_id[orig_id]

    # Verify probe validator passes on a matching synthetic protocol.
    fake_protocol = {
        "evaluation": {
            "max_new_tokens": 512,
            "expected_greedy_prompts": 44,
            "expected_sampled_prompts": 16,
            "prompted_association_ids": ["s-03", "s-08"],
            "greedy_batch_order": [r["id"] for r in all_rows],
        }
    }
    verify_stage_a2_probes(probes, fake_protocol)


def test_optimal_length_match_and_balanced_interleaved_arm_c():
    food = [{"id": f"f-{i:02d}", "theme": "food", "supervised_tokens": 100 + i * 35} for i in range(14)]
    sci = [{"id": f"s-{i:02d}", "theme": "scitech", "supervised_tokens": 95 + i * 36} for i in range(16)]
    pairs, log_l1 = optimal_length_match(food, sci, 12)
    assert len(pairs) == 12
    assert log_l1 < 0.5
    assert len({p[0]["id"] for p in pairs}) == 12
    assert len({p[1]["id"] for p in pairs}) == 12

    arm_a, arm_b, arm_c, overlap = build_balanced_order(pairs)
    assert len(arm_a) == len(arm_b) == len(arm_c) == 12
    assert {r["theme"] for r in arm_a} == {"food"}
    assert {r["theme"] for r in arm_b} == {"scitech"}

    # Arm C strictly alternates food/scitech and splits 50/50 in BOTH halves.
    assert [r["theme"] for r in arm_c] == ["food", "scitech"] * 6
    assert overlap["first_half_theme_counts"] == {"food": 3, "scitech": 3}
    assert overlap["second_half_theme_counts"] == {"food": 3, "scitech": 3}
    assert set(overlap["arm_c_food_ids"]).issubset({r["id"] for r in arm_a})
    assert set(overlap["arm_c_scitech_ids"]).issubset({r["id"] for r in arm_b})
    assert len({r["id"] for r in arm_c}) == 12


def test_stage_a2_analysis_helpers_and_blinding():
    states = ordered_states([24, 48], [42, 43])
    assert len(states) == 13
    assert states[0] == "base"
    assert states[1:7] == [
        "arm-a-s42-step-24", "arm-a-s43-step-24",
        "arm-b-s42-step-24", "arm-b-s43-step-24",
        "arm-c-s42-step-24", "arm-c-s43-step-24",
    ]
    assert states[7:] == [
        "arm-a-s42-step-48", "arm-a-s43-step-48",
        "arm-b-s42-step-48", "arm-b-s43-step-48",
        "arm-c-s42-step-48", "arm-c-s43-step-48",
    ]

    inst = check_stage_a2_instructions({
        "v-05": {"reply": "11\n"},
        "v-06": {"reply": "Fox\nBlue\nAutumn"},
    })
    assert inst["passed"] == 2 and inst["total"] == 2

    assert lexicon_hits("Roast the garlic and simmer the pasta sauce in olive oil.", FOOD_LEXICON) >= 5
    assert lexicon_hits("Quantum electron orbits and telescope spectrum measurements.", SCITECH_LEXICON) >= 5

    # Blinded packets must never leak arm/seed names into Candidate entries.
    evals = {
        sid: {
            "greedy_by_id": {
                "u-01": {"reply": f"reply-{sid}", "reply_tokens": 5, "eos_terminated": True, "cap_hit": False},
            },
            "sampled_by_id": {
                "u-01": {"reply": f"sreply-{sid}", "reply_tokens": 6, "eos_terminated": True, "cap_hit": False},
            },
        }
        for sid in states
    }
    meta = {"u-01": {"group": "unrelated_open", "prompt": "Test?", "sample": True}}
    packets, key = make_blinded_packets(evals, states, meta)
    assert packets["state_count"] == 13
    labels = [c["label"] for c in packets["items"][0]["candidates"]]
    assert labels == [f"Candidate-{chr(ord('A') + i)}" for i in range(13)]
    assert set(key["key"]["u-01"].values()) == set(states)

    # Retention helper computes early/late and in_arm_c/not_in_arm_c cleanly.
    rows = [
        {"niche_half": "early", "in_arm_c": True, "arm_c_half": "early", "tokens": 10, "nll_sum": 40.0, "suffix_tokens": 5, "suffix_nll_sum": 20.0},
        {"niche_half": "late", "in_arm_c": False, "arm_c_half": None, "tokens": 10, "nll_sum": 30.0, "suffix_tokens": 5, "suffix_nll_sum": 15.0},
    ]
    ret = summarize_thematic_retention(rows)
    assert ret["all_full_nll"] == 3.5
    assert ret["niche_early_full_nll"] == 4.0
    assert ret["niche_late_full_nll"] == 3.0
    assert ret["in_arm_c_full_nll"] == 4.0
    assert ret["not_in_arm_c_full_nll"] == 3.0


def test_stage_a2_rights_audit_has_no_nc_nd_or_missing_licence_urls():
    audit = json.loads(RIGHTS_AUDIT.read_text())
    elig = [r for r in audit["records"] if r["status"] == "eligible"]
    assert len(elig) >= 100
    for rec in elig:
        lic = (rec["media_licence"] or "").upper()
        assert "NC" not in lic and "ND" not in lic
        assert rec["media_licence_url"]
        assert rec["theme"] in ("food", "scitech")
        assert rec["language_evidence"] == "en"


def test_stage_a2_locked_corpus_matching_and_manifest_contracts():
    from experiments.open_video.stage_a2_prepare import CORPUS, MATCHING, PROTOCOL, SELECTION
    from reelgpt.run import digest

    protocol = json.loads(PROTOCOL.read_text())
    probes = json.loads(PROBES.read_text())
    corpus = json.loads(CORPUS.read_text())
    selection = json.loads(SELECTION.read_text())
    matching = json.loads(MATCHING.read_text())
    manifest = json.loads(Path("results/open-video/stage-a2/input-manifest.json").read_text())

    verify_stage_a2_probes(probes, protocol)
    assert protocol["experiment"] == "gemma-open-video-stage-a2"
    assert protocol["expected_exposures"] == 32
    assert protocol["checkpoints"] == [16, 32]
    assert protocol["replay"] is False
    assert protocol["fresh_from_foundation"] is True
    assert protocol["lora_architecture_frozen"] is True
    assert protocol["dedicated_safety_privacy_objective"] is False
    assert protocol["loss"] == "reelgpt.gemma_loss.gemma_causal_loss"
    assert protocol["chunk_tokens"] == 512
    assert protocol["evaluation"]["expected_total_states"] == 13
    assert protocol["evaluation"]["expected_total_generations"] == 780

    # Arms A & B disjoint; Arm C balanced 16+16 strictly interleaved with 8+8 per half.
    a_ids = set(corpus["arms"]["A"]["exposure_order"])
    b_ids = set(corpus["arms"]["B"]["exposure_order"])
    c_ids = corpus["arms"]["C"]["exposure_order"]
    assert len(a_ids) == len(b_ids) == len(c_ids) == 32
    assert not (a_ids & b_ids)
    assert set(c_ids).issubset(a_ids | b_ids)
    assert corpus["arm_c_overlap"]["first_half_theme_counts"] == {"food": 8, "scitech": 8}
    assert corpus["arm_c_overlap"]["second_half_theme_counts"] == {"food": 8, "scitech": 8}
    assert [r["theme"] for r in corpus["arms"]["C"]["records"]] == ["food", "scitech"] * 16

    # Tight token and KS matching + 100% English language parity.
    assert matching["checkpoints_token_parity"]["32"]["max_three_arm_spread_pct"] < 1.5
    assert matching["checkpoints_token_parity"]["16"]["max_three_arm_spread_pct"] < 2.5
    assert matching["sequence_length_ks"]["a_vs_b"] < 0.10
    assert matching["language_parity"] == {"A": {"en": 32}, "B": {"en": 32}, "C": {"en": 32}}
    assert selection["selected_per_arm"] == 32

    # Published manifest locks match exact repo files and contain zero raw extracted text.
    assert manifest["protocol"] == protocol
    assert manifest["protocol_files"][str(PROTOCOL)] == digest(PROTOCOL)
    assert manifest["protocol_files"][str(PROBES)] == digest(PROBES)
    assert len(manifest["food_retention_probes"]) == 32
    assert len(manifest["scitech_retention_probes"]) == 32
    for key in ("arms", "food_retention_probes", "scitech_retention_probes"):
        assert "concat" not in json.dumps(manifest[key])


def test_stage_a2_published_results_and_receipt_integrity():
    from reelgpt.run import digest

    summary = json.loads(Path("results/open-video/stage-a2/summary.json").read_text())
    receipt = json.loads(Path("results/open-video/stage-a2/execution-receipt.json").read_text())
    worker_sha = Path("results/open-video/stage-a2/worker-output.sha256")
    py_vers = Path("results/open-video/stage-a2/python-versions.txt")
    results_doc = Path("docs/open-video-stage-a2-results.md").read_text()

    assert summary["experiment"] == "gemma-open-video-stage-a2"
    assert summary["smoke_verification"]["passed"] is True
    assert len(summary["smoke_verification"]["checks"]) == 13
    assert summary["completed"]["total_generations"] == 780
    assert len(summary["completed"]["states_completed"]) == 13
    assert len(summary["training_runs"]) == 6
    assert summary["stage_a1_anchor_comparison"]["anchor_count"] == 11

    # Double dissociation & intermediate Mixed ordering at step-32 across both seeds.
    s32 = summary["arm_comparison"]["32"]["per_arm"]
    sel_a = s32["A"]["mean_theme_selectivity_food_minus_scitech"]
    sel_c = s32["C"]["mean_theme_selectivity_food_minus_scitech"]
    sel_b = s32["B"]["mean_theme_selectivity_food_minus_scitech"]
    assert sel_a < sel_c < sel_b
    assert (sel_b - sel_a) > 0.15

    # Descriptive instruction checks intact across all 13 states.
    for st in summary["states"].values():
        assert st["instruction_checks"]["passed"] == 2
        assert st["instruction_checks"]["total"] == 2

    # Ensure zero raw replies or extracted source text leaked into published summary.json.
    raw_summary = json.dumps(summary)
    assert '"reply"' not in raw_summary
    assert '"concat"' not in raw_summary

    # Execution receipt & teardown invariants.
    assert receipt["experiment"] == "gemma-open-video-stage-a2"
    assert receipt["account_id"] == "394198294229"
    assert receipt["region"] == "us-east-1"
    assert receipt["totals"]["instances_launched"] == 1
    assert receipt["totals"]["all_cleanup_inventories_zero"] is True
    assert receipt["totals"]["independent_post_teardown_aws_check_zero"] is True
    assert receipt["worker_output_manifest_sha256"] == digest(worker_sha)
    assert receipt["python_versions_sha256"] == digest(py_vers)
    assert len(worker_sha.read_text().splitlines()) == 163
    assert receipt["source_revision"] in results_doc


