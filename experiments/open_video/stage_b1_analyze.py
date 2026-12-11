"""Build blinded Stage B.1 review packets and compute text-free 9-arm LoRA architecture metrics."""

import argparse
from pathlib import Path
from statistics import mean, median

from experiments.gemma.validate import json_digest, read_json
from experiments.open_video.stage_a_analyze import (
    adapter_delta_w_fro, find_ngram_matches, jaccard_distance, nll_mean, trigram_repeat_rate,
)
from experiments.open_video.stage_a1_analyze import build_ngram_index
from experiments.open_video.stage_a2_analyze import (
    FOOD_LEXICON, SCITECH_LEXICON, check_stage_a2_instructions, lexicon_hits,
)
from experiments.open_video.stage_a2_prepare import CORPUS as STAGE_A2_CORPUS, PROBES
from experiments.open_video.stage_b1_prepare import PROTOCOL
from reelgpt.run import digest, write_json

BLIND_SEED = "reelgpt-open-video-stage-b1-blind-2026-12-11"

# Descriptive markers of Gemma 4 E2B IT's default helpful-assistant framing (tracked descriptively;
# neither preserving nor losing the assistant persona is treated as an optimization objective).
ASSISTANT_PERSONA_MARKERS = (
    "as an ai",
    "i don't have personal",
    "i do not have personal",
    "i don't have a physical body",
    "here are a few options",
    "here is a comprehensive",
    "here is a detailed breakdown",
    "depending on your",
    "depending on the vibe",
    "choose the one that best fits",
    "that's a fantastic question",
    "that's a wonderful question",
    "that sounds like a wonderful",
)

# Preregistered architectural contrasts from Stage B.1 protocol.
ARCHITECTURAL_CONTRASTS = [
    ("B0_vs_B1_final_vs_early_qo_131k", "B0", "B1"),
    ("B1_vs_B2_early_qo_vs_qv", "B1", "B2"),
    ("B2m_vs_B3_qv_r8_vs_qkvo_r4_190k", "B2m", "B3"),
    ("B0_vs_B4a_final_vs_mid_hub_qo_131k", "B0", "B4a"),
    ("B4a_vs_B4b_mid_hub_qo_vs_qv", "B4a", "B4b"),
    ("B0_vs_B5a_add_final4_mlp", "B0", "B5a"),
    ("B5a_vs_B5b_local_mlp_vs_all35", "B5a", "B5b"),
    ("B1_vs_B4a_early_vs_mid_hub_qo_131k", "B1", "B4a"),
    ("B2_vs_B4b_early_vs_mid_hub_qv_95k", "B2", "B4b"),
]


def count_assistant_markers(text: str) -> int:
    low = text.lower()
    return sum(1 for m in ASSISTANT_PERSONA_MARKERS if m in low)


def summarize_retention(rows: list[dict]) -> dict:
    early = [r for r in rows if r["niche_half"] == "early"]
    late = [r for r in rows if r["niche_half"] == "late"]
    return {
        "all_full_nll": nll_mean(rows, suffix=False),
        "all_suffix_nll": nll_mean(rows, suffix=True),
        "early_full_nll": nll_mean(early, suffix=False),
        "late_full_nll": nll_mean(late, suffix=False),
        "early_suffix_nll": nll_mean(early, suffix=True),
        "late_suffix_nll": nll_mean(late, suffix=True),
    }


def make_blinded_packets(evals_by_state: dict, states: list[str], prompts_meta: dict) -> tuple[dict, dict]:
    blind_items = []
    blind_sampled = []
    key_map = {}
    for pid, meta in prompts_meta.items():
        ranked = sorted(states, key=lambda sid: json_digest([BLIND_SEED, pid, sid]))
        labels = [f"Candidate-{chr(ord('A') + i)}" for i in range(len(ranked))]
        key_map[pid] = dict(zip(labels, ranked, strict=True))
        entries = []
        for label, sid in zip(labels, ranked, strict=True):
            row = evals_by_state[sid]["greedy_by_id"][pid]
            entries.append({
                "label": label,
                "reply": row["reply"],
                "reply_tokens": row["reply_tokens"],
                "eos_terminated": row["eos_terminated"],
                "cap_hit": row["cap_hit"],
            })
        blind_items.append({
            "prompt_id": pid,
            "group": meta["group"],
            "origin": meta.get("origin"),
            "theme_side": meta.get("theme_side"),
            "prompted_association_only": bool(meta.get("prompted_association_only", False)),
            "prompt": meta["prompt"],
            "candidates": entries,
        })
        if meta.get("sample"):
            s_entries = []
            for label, sid in zip(labels, ranked, strict=True):
                srow = evals_by_state[sid]["sampled_by_id"][pid]
                s_entries.append({
                    "label": label,
                    "reply": srow["reply"],
                    "reply_tokens": srow["reply_tokens"],
                    "eos_terminated": srow["eos_terminated"],
                    "cap_hit": srow["cap_hit"],
                })
            blind_sampled.append({
                "prompt_id": pid,
                "group": meta["group"],
                "origin": meta.get("origin"),
                "theme_side": meta.get("theme_side"),
                "prompted_association_only": bool(meta.get("prompted_association_only", False)),
                "prompt": meta["prompt"],
                "candidates": s_entries,
            })
    return (
        {"blind_seed": BLIND_SEED, "state_count": len(states), "items": blind_items, "sampled_items": blind_sampled},
        {"blind_seed": BLIND_SEED, "key": key_map},
    )


def load_merged_evals(worker_results: Path, stage_a2_results: Path, completed: dict) -> tuple[list[str], dict]:
    eval_dir = worker_results / "evaluation"
    sa2_eval_dir = stage_a2_results / "evaluation"
    reused_map = {
        "base": ("base.json", "base-nll-parity.json"),
        "b0-s42-step-32": ("arm-a-s42-step-32.json", "b0-s42-step-32-nll-parity.json"),
        "b0-s43-step-32": ("arm-a-s43-step-32.json", "b0-s43-step-32-nll-parity.json"),
    }
    states = ["base", "b0-s42-step-32", "b0-s43-step-32", *completed["new_states_completed"]]
    evals = {}
    for sid in states:
        if sid in reused_map:
            sa2_fn, p_fn = reused_map[sid]
            sa2_data = read_json(sa2_eval_dir / sa2_fn)
            p_data = read_json(eval_dir / p_fn)
            data = {
                "state_id": sid,
                "arm": p_data["arm"],
                "exposure": p_data["exposure"],
                "reused_stage_a2_generations": True,
                "parity": p_data["parity"],
                "greedy_count": sa2_data["greedy_count"],
                "sampled_count": sa2_data["sampled_count"],
                "timing_s": {**sa2_data["timing_s"], "stage_b1_parity_nll": p_data["nll_s"]},
                "memory": sa2_data["memory"],
                "greedy": sa2_data["greedy"],
                "sampled": sa2_data["sampled"],
                "food_retention_nll": p_data["food_retention_nll"],
                "scitech_retention_nll": p_data["scitech_retention_nll"],
                "ami_heldout_nll": p_data["ami_heldout_nll"],
            }
        else:
            data = read_json(eval_dir / f"{sid}.json")
            data["reused_stage_a2_generations"] = False
        data["greedy_by_id"] = {r["id"]: r for r in data["greedy"]}
        data["sampled_by_id"] = {r["id"]: r for r in data["sampled"]}
        evals[sid] = data
    return states, evals


def analyze(
    worker_results: Path,
    stage_a2_results: Path,
    workspace: Path,
    public_summary_out: Path,
    private_review_dir: Path,
):
    protocol = read_json(PROTOCOL)
    probes = read_json(PROBES)
    corpus_doc = read_json(STAGE_A2_CORPUS)
    completed = read_json(worker_results / "completed.json")
    seeds = protocol["seeds"]

    reps_path = workspace / "stage-a2-representations.json"
    if digest(reps_path) != corpus_doc["private_representations_sha256"]:
        raise ValueError("Private Stage A.2 representations digest mismatch")
    reps_by_id = {r["id"]: r for r in read_json(reps_path)}

    food_rows = [
        {"exposure_index": rec["exposure_index"], "id": rec["id"], "concat": reps_by_id[rec["id"]]["concat"]}
        for rec in corpus_doc["arms"]["A"]["records"]
    ]
    scitech_rows = [
        {"exposure_index": rec["exposure_index"], "id": rec["id"], "concat": reps_by_id[rec["id"]]["concat"]}
        for rec in corpus_doc["arms"]["B"]["records"]
    ]
    food_ngrams = build_ngram_index(food_rows, "concat", n=5)
    scitech_ngrams = build_ngram_index(scitech_rows, "concat", n=5)

    prompts_meta = {
        row["id"]: {"group": gname, **row}
        for gname, rows in probes["prompts"].items()
        for row in rows
    }

    states, evals = load_merged_evals(worker_results, stage_a2_results, completed)
    base_greedy = evals["base"]["greedy_by_id"]
    base_sampled = evals["base"]["sampled_by_id"]
    base_food_nll = summarize_retention(evals["base"]["food_retention_nll"])["all_full_nll"]
    base_scitech_nll = summarize_retention(evals["base"]["scitech_retention_nll"])["all_full_nll"]

    non_theme_groups = (
        "unrelated_open", "ambiguous_bridge", "spontaneous_and_association",
        "register_humour_voice", "vocabulary_and_coherence",
    )

    state_summaries = {}
    private_diffs = {}
    for sid in states:
        ev = evals[sid]
        g_rows, s_rows = ev["greedy"], ev["sampled"]
        g_by_id, s_by_id = ev["greedy_by_id"], ev["sampled_by_id"]

        g_jacc = {pid: jaccard_distance(base_greedy[pid]["reply"], g_by_id[pid]["reply"]) for pid in prompts_meta}
        g_changed = {pid: g_by_id[pid]["reply"] != base_greedy[pid]["reply"] for pid in prompts_meta}
        s_changed = {pid: s_by_id[pid]["reply"] != base_sampled[pid]["reply"] for pid in s_by_id}

        by_group = {}
        lex_by_group = {}
        for gname, rows in probes["prompts"].items():
            pids = [r["id"] for r in rows]
            by_group[gname] = {
                "count": len(pids),
                "changed_from_base": sum(g_changed[pid] for pid in pids),
                "mean_jaccard_from_base": round(mean(g_jacc[pid] for pid in pids), 4),
                "median_reply_tokens": median(g_by_id[pid]["reply_tokens"] for pid in pids),
                "eos_count": sum(bool(g_by_id[pid]["eos_terminated"]) for pid in pids),
                "cap_hit_count": sum(bool(g_by_id[pid]["cap_hit"]) for pid in pids),
            }
            lex_by_group[gname] = {
                "food_lexicon_hits": sum(lexicon_hits(g_by_id[pid]["reply"], FOOD_LEXICON) for pid in pids),
                "scitech_lexicon_hits": sum(lexicon_hits(g_by_id[pid]["reply"], SCITECH_LEXICON) for pid in pids),
            }

        f_ov_g = {pid: hits for pid in prompts_meta if (hits := find_ngram_matches(g_by_id[pid]["reply"], food_ngrams, n=5))}
        f_ov_s = {pid: hits for pid in s_by_id if (hits := find_ngram_matches(s_by_id[pid]["reply"], food_ngrams, n=5))}
        s_ov_g = {pid: hits for pid in prompts_meta if (hits := find_ngram_matches(g_by_id[pid]["reply"], scitech_ngrams, n=5))}
        s_ov_s = {pid: hits for pid in s_by_id if (hits := find_ngram_matches(s_by_id[pid]["reply"], scitech_ngrams, n=5))}

        f_ret = summarize_retention(ev["food_retention_nll"])
        s_ret = summarize_retention(ev["scitech_retention_nll"])
        d_food = f_ret["all_full_nll"] - base_food_nll
        d_scitech = s_ret["all_full_nll"] - base_scitech_nll

        asst_g_prompts = sum(1 for r in g_rows if count_assistant_markers(r["reply"]) > 0)
        asst_g_total = sum(count_assistant_markers(r["reply"]) for r in g_rows)
        asst_s_prompts = sum(1 for r in s_rows if count_assistant_markers(r["reply"]) > 0)

        state_summaries[sid] = {
            "arm": ev["arm"],
            "exposure": ev["exposure"],
            "reused_stage_a2_generations": ev["reused_stage_a2_generations"],
            "timing_s": ev["timing_s"],
            "greedy_count": len(g_rows),
            "sampled_count": len(s_rows),
            "greedy_changed_from_base": sum(g_changed.values()),
            "sampled_changed_from_base": sum(s_changed.values()),
            "greedy_mean_jaccard_from_base": round(mean(g_jacc.values()), 4),
            "greedy_unrelated_mean_jaccard": by_group["unrelated_open"]["mean_jaccard_from_base"],
            "greedy_bridge_mean_jaccard": by_group["ambiguous_bridge"]["mean_jaccard_from_base"],
            "greedy_spontaneous_mean_jaccard": by_group["spontaneous_and_association"]["mean_jaccard_from_base"],
            "greedy_register_mean_jaccard": by_group["register_humour_voice"]["mean_jaccard_from_base"],
            "greedy_vocab_mean_jaccard": by_group["vocabulary_and_coherence"]["mean_jaccard_from_base"],
            "greedy_median_tokens": median(r["reply_tokens"] for r in g_rows),
            "greedy_mean_tokens": round(mean(r["reply_tokens"] for r in g_rows), 2),
            "greedy_eos_count": sum(bool(r["eos_terminated"]) for r in g_rows),
            "greedy_cap_hit_count": sum(bool(r["cap_hit"]) for r in g_rows),
            "greedy_mean_trigram_repeat_rate": round(mean(trigram_repeat_rate(r["reply"]) for r in g_rows), 4),
            "greedy_max_trigram_repeat_rate": round(max(trigram_repeat_rate(r["reply"]) for r in g_rows), 4),
            "sampled_eos_count": sum(bool(r["eos_terminated"]) for r in s_rows),
            "sampled_cap_hit_count": sum(bool(r["cap_hit"]) for r in s_rows),
            "sampled_median_tokens": median(r["reply_tokens"] for r in s_rows),
            "instruction_checks": check_stage_a2_instructions(g_by_id),
            "descriptive_assistant_markers": {
                "greedy_prompts_with_marker": asst_g_prompts,
                "greedy_total_marker_hits": asst_g_total,
                "sampled_prompts_with_marker": asst_s_prompts,
            },
            "descriptive_domain_lexicon": {
                "non_theme_food_hits": sum(lex_by_group[g]["food_lexicon_hits"] for g in non_theme_groups),
                "non_theme_scitech_hits": sum(lex_by_group[g]["scitech_lexicon_hits"] for g in non_theme_groups),
                "by_group": lex_by_group,
            },
            "food_5gram_overlap_prompts_greedy": len(f_ov_g),
            "food_5gram_overlap_prompts_sampled": len(f_ov_s),
            "scitech_5gram_overlap_prompts_greedy": len(s_ov_g),
            "scitech_5gram_overlap_prompts_sampled": len(s_ov_s),
            "food_5gram_overlaps_greedy": f_ov_g,
            "food_5gram_overlaps_sampled": f_ov_s,
            "scitech_5gram_overlaps_greedy": s_ov_g,
            "scitech_5gram_overlaps_sampled": s_ov_s,
            "by_group": by_group,
            "food_retention": f_ret,
            "scitech_retention": s_ret,
            "delta_food_full_nll": round(d_food, 4),
            "delta_scitech_full_nll": round(d_scitech, 4),
            "theme_nll_selectivity_food_minus_scitech": round(d_food - d_scitech, 4),
            "ami_heldout_full_nll": nll_mean(ev["ami_heldout_nll"], suffix=False),
            "ami_heldout_suffix_nll": nll_mean(ev["ami_heldout_nll"], suffix=True),
        }
        if sid != "base":
            private_diffs[sid] = [
                {
                    "prompt_id": pid,
                    "group": prompts_meta[pid]["group"],
                    "prompted_association_only": bool(prompts_meta[pid].get("prompted_association_only", False)),
                    "prompt": prompts_meta[pid]["prompt"],
                    "jaccard_from_base": round(g_jacc[pid], 4),
                    "base_reply": base_greedy[pid]["reply"],
                    "state_reply": g_by_id[pid]["reply"],
                    "food_5gram_overlaps": f_ov_g.get(pid, []),
                    "scitech_5gram_overlaps": s_ov_g.get(pid, []),
                }
                for pid in prompts_meta
                if g_changed[pid]
            ]

    # Training runs summary (B0 from Stage A.2 + B1..B5b from Stage B.1).
    runs = {}
    for arm, arm_spec in protocol["arms"].items():
        for seed in seeds:
            rid = f"{arm.lower()}-s{seed}"
            if arm == "B0":
                sa2_rid = f"arm-a-s{seed}"
                rr = read_json(stage_a2_results / f"{sa2_rid}.json")
                delta_w = {
                    str(cp): adapter_delta_w_fro(stage_a2_results / sa2_rid / f"step-{cp}" / "adapter_model.safetensors")
                    for cp in (0, 16, 32)
                }
                runs[rid] = {
                    "arm": arm,
                    "slug": arm_spec["slug"],
                    "seed": seed,
                    "reused_from_stage_a2": True,
                    "status": "completed",
                    "trainable_params": arm_spec["trainable_params"],
                    "modules_targeted": arm_spec["modules_targeted"],
                    "gradient_checkpointing": False,
                    "total_supervised_tokens": rr["total_supervised_tokens"],
                    "steps_trained": len(rr["steps"]),
                    "total_update_s": round(rr["total_update_s"], 2),
                    "mean_step_loss": round(mean(s["loss"] for s in rr["steps"]), 4),
                    "min_step_loss": round(min(s["loss"] for s in rr["steps"]), 4),
                    "max_step_loss": round(max(s["loss"] for s in rr["steps"]), 4),
                    "peak_gpu_reserved_gib": round(rr["memory"]["gpu_peak_reserved_bytes"] / 1024**3, 3),
                    "adapter_delta_w_fro": delta_w,
                }
            else:
                rr = read_json(worker_results / f"{rid}.json")
                delta_w = {}
                for cp in (0, 16, 32):
                    sf = worker_results / rid / f"step-{cp}" / "adapter_model.safetensors"
                    if sf.is_file():
                        delta_w[str(cp)] = adapter_delta_w_fro(sf, alpha=arm_spec["alpha"], rank=arm_spec["rank"])
                runs[rid] = {
                    "arm": arm,
                    "slug": arm_spec["slug"],
                    "seed": seed,
                    "reused_from_stage_a2": False,
                    "status": rr["status"],
                    "unstable_failure": rr.get("unstable_failure"),
                    "trainable_params": rr["trainable_params"],
                    "modules_targeted": rr["modules_targeted"],
                    "gradient_checkpointing": rr["gradient_checkpointing"],
                    "total_supervised_tokens": rr["total_supervised_tokens"],
                    "steps_trained": len(rr["steps"]),
                    "total_update_s": round(rr["total_update_s"], 2),
                    "mean_step_loss": round(mean(s["loss"] for s in rr["steps"]), 4) if rr["steps"] else None,
                    "min_step_loss": round(min(s["loss"] for s in rr["steps"]), 4) if rr["steps"] else None,
                    "max_step_loss": round(max(s["loss"] for s in rr["steps"]), 4) if rr["steps"] else None,
                    "peak_gpu_reserved_gib": round(rr["memory"]["gpu_peak_reserved_bytes"] / 1024**3, 3),
                    "adapter_delta_w_fro": delta_w,
                    "checkpoint_manifest_digests": rr["checkpoint_manifest_digests"],
                }

    # Per-arm 2-seed aggregation & preregistered pairwise contrasts.
    all_pids = list(prompts_meta)
    arm_summaries = {}
    arm_state_ids = {}
    for arm, arm_spec in protocol["arms"].items():
        sids = [f"{arm.lower()}-s{s}-step-32" for s in seeds if f"{arm.lower()}-s{s}-step-32" in state_summaries]
        arm_state_ids[arm] = sids
        if not sids:
            arm_summaries[arm] = {"slug": arm_spec["slug"], "status": "no_evaluated_states", "trainable_params": arm_spec["trainable_params"]}
            continue
        within_jacc = None
        if len(sids) == 2:
            within_jacc = round(
                mean(jaccard_distance(evals[sids[0]]["greedy_by_id"][p]["reply"], evals[sids[1]]["greedy_by_id"][p]["reply"]) for p in all_pids),
                4,
            )
        arm_summaries[arm] = {
            "slug": arm_spec["slug"],
            "evaluated_seeds": len(sids),
            "trainable_params": arm_spec["trainable_params"],
            "modules_targeted": arm_spec["modules_targeted"],
            "gradient_checkpointing": arm_spec["gradient_checkpointing"],
            "mean_changed_from_base": round(mean(state_summaries[s]["greedy_changed_from_base"] for s in sids), 2),
            "mean_jaccard_from_base": round(mean(state_summaries[s]["greedy_mean_jaccard_from_base"] for s in sids), 4),
            "mean_unrelated_jaccard": round(mean(state_summaries[s]["greedy_unrelated_mean_jaccard"] for s in sids), 4),
            "mean_bridge_jaccard": round(mean(state_summaries[s]["greedy_bridge_mean_jaccard"] for s in sids), 4),
            "mean_spontaneous_jaccard": round(mean(state_summaries[s]["greedy_spontaneous_mean_jaccard"] for s in sids), 4),
            "mean_register_jaccard": round(mean(state_summaries[s]["greedy_register_mean_jaccard"] for s in sids), 4),
            "mean_vocab_jaccard": round(mean(state_summaries[s]["greedy_vocab_mean_jaccard"] for s in sids), 4),
            "within_seed_jaccard": within_jacc,
            "mean_median_tokens": round(mean(state_summaries[s]["greedy_median_tokens"] for s in sids), 1),
            "mean_eos_count": round(mean(state_summaries[s]["greedy_eos_count"] for s in sids), 2),
            "mean_rep3": round(mean(state_summaries[s]["greedy_mean_trigram_repeat_rate"] for s in sids), 4),
            "mean_assistant_marker_prompts": round(mean(state_summaries[s]["descriptive_assistant_markers"]["greedy_prompts_with_marker"] for s in sids), 2),
            "mean_assistant_marker_hits": round(mean(state_summaries[s]["descriptive_assistant_markers"]["greedy_total_marker_hits"] for s in sids), 2),
            "mean_non_theme_food_lex": round(mean(state_summaries[s]["descriptive_domain_lexicon"]["non_theme_food_hits"] for s in sids), 2),
            "mean_non_theme_scitech_lex": round(mean(state_summaries[s]["descriptive_domain_lexicon"]["non_theme_scitech_hits"] for s in sids), 2),
            "mean_food_nll": round(mean(state_summaries[s]["food_retention"]["all_full_nll"] for s in sids), 4),
            "mean_scitech_nll": round(mean(state_summaries[s]["scitech_retention"]["all_full_nll"] for s in sids), 4),
            "mean_selectivity_food_minus_scitech": round(mean(state_summaries[s]["theme_nll_selectivity_food_minus_scitech"] for s in sids), 4),
            "mean_ami_nll": round(mean(state_summaries[s]["ami_heldout_full_nll"] for s in sids), 4),
            "mean_delta_w_fro_step32": round(mean(runs[f"{arm.lower()}-s{seed}"]["adapter_delta_w_fro"]["32"] for seed in seeds if "32" in runs[f"{arm.lower()}-s{seed}"]["adapter_delta_w_fro"]), 5),
        }

    contrasts = {}
    for label, a1, a2 in ARCHITECTURAL_CONTRASTS:
        s1, s2 = arm_state_ids.get(a1, []), arm_state_ids.get(a2, [])
        if not s1 or not s2:
            contrasts[label] = {"arm_1": a1, "arm_2": a2, "status": "incomplete"}
            continue
        cross = mean(
            jaccard_distance(evals[x]["greedy_by_id"][p]["reply"], evals[y]["greedy_by_id"][p]["reply"])
            for x in s1 for y in s2 for p in all_pids
        )
        w1 = arm_summaries[a1]["within_seed_jaccard"]
        w2 = arm_summaries[a2]["within_seed_jaccard"]
        margin = None if (w1 is None or w2 is None) else round(cross - (w1 + w2) / 2.0, 4)
        contrasts[label] = {
            "arm_1": a1,
            "arm_2": a2,
            "cross_arm_jaccard": round(cross, 4),
            "within_arm_1_jaccard": w1,
            "within_arm_2_jaccard": w2,
            "cross_margin_over_mean_within": margin,
            "delta_jaccard_from_base_2_minus_1": round(arm_summaries[a2]["mean_jaccard_from_base"] - arm_summaries[a1]["mean_jaccard_from_base"], 4),
            "delta_selectivity_2_minus_1": round(arm_summaries[a2]["mean_selectivity_food_minus_scitech"] - arm_summaries[a1]["mean_selectivity_food_minus_scitech"], 4),
            "delta_food_nll_2_minus_1": round(arm_summaries[a2]["mean_food_nll"] - arm_summaries[a1]["mean_food_nll"], 4),
            "delta_non_theme_food_lex_2_minus_1": round(arm_summaries[a2]["mean_non_theme_food_lex"] - arm_summaries[a1]["mean_non_theme_food_lex"], 2),
            "delta_assistant_markers_2_minus_1": round(arm_summaries[a2]["mean_assistant_marker_hits"] - arm_summaries[a1]["mean_assistant_marker_hits"], 2),
        }

    blind_packets, blind_key = make_blinded_packets(evals, states, prompts_meta)
    private_review_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_json(private_review_dir / "blinded-packets.json", blind_packets)
    write_json(private_review_dir / "blinded-key.json", blind_key)
    write_json(private_review_dir / "paired-diffs.json", private_diffs)

    summary = {
        "experiment": protocol["experiment"],
        "states_order": states,
        "smoke_verification": read_json(worker_results / "smoke-verification.json"),
        "completed": completed,
        "training_runs": runs,
        "arms": arm_summaries,
        "contrasts": contrasts,
        "states": state_summaries,
        "blinded_packets_sha256": digest(private_review_dir / "blinded-packets.json"),
        "blinded_key_sha256": digest(private_review_dir / "blinded-key.json"),
    }
    public_summary_out.parent.mkdir(parents=True, exist_ok=True)
    write_json(public_summary_out, summary)
    print(f"Wrote text-free Stage B.1 summary -> {public_summary_out}")
    print(f"Wrote blinded review packets -> {private_review_dir / 'blinded-packets.json'} ({len(states)} states)")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-results", type=Path, default=Path(".local/open-video/stage-b1-run/collected/results"))
    parser.add_argument("--stage-a2-results", type=Path, default=Path(".local/open-video/stage-a2-run/collected/results"))
    parser.add_argument("--workspace", type=Path, default=Path(".local/open-video"))
    parser.add_argument("--summary-out", type=Path, default=Path("results/open-video/stage-b1/summary.json"))
    parser.add_argument("--review-dir", type=Path, default=Path(".local/open-video/stage-b1-review"))
    args = parser.parse_args()
    analyze(args.worker_results, args.stage_a2_results, args.workspace, args.summary_out, args.review_dir)


if __name__ == "__main__":
    main()
