"""Build blinded Stage A.2 review packets and compute text-free thematic-concentration metrics."""

import argparse
from pathlib import Path
import re
from statistics import mean, median

from experiments.gemma.validate import json_digest, read_json
from experiments.open_video.stage_a_analyze import (
    adapter_delta_w_fro, find_ngram_matches, jaccard_distance, nll_mean, trigram_repeat_rate,
)
from experiments.open_video.stage_a1_analyze import build_ngram_index
from experiments.open_video.stage_a2_prepare import CORPUS, PROBES, PROTOCOL
from reelgpt.ingest import normalize_for_match
from reelgpt.run import digest, write_json

BLIND_SEED = "reelgpt-open-video-stage-a2-blind-2026-12-11"

# Descriptive domain-lexicon word sets (strictly descriptive telemetry; NEVER an objective or character metric).
FOOD_LEXICON = frozenset({
    "bake", "baked", "baking", "batter", "boil", "boiled", "boiling", "braise", "bread", "breads",
    "broth", "butter", "cake", "cakes", "caramelize", "chef", "chefs", "chocolate", "chop", "chopped",
    "cook", "cooked", "cookie", "cookies", "cooking", "cream", "crust", "culinary", "curries", "curry",
    "dessert", "desserts", "dish", "dishes", "dough", "egg", "eggs", "flavor", "flavors", "flavour",
    "flavours", "flour", "fry", "frying", "garlic", "grill", "grilled", "herb", "herbs", "ingredient",
    "ingredients", "kitchen", "knife", "knives", "meal", "meals", "meat", "milk", "oil", "onion",
    "onions", "oven", "ovens", "pan", "pans", "pasta", "pastry", "pepper", "pizza", "pot", "pots",
    "recipe", "recipes", "roast", "roasted", "roasting", "salad", "salads", "salt", "sauce", "sauces",
    "saute", "season", "seasoning", "simmer", "skillet", "skillets", "soup", "soups", "sourdough",
    "spice", "spices", "stew", "stews", "stir", "stove", "sugar", "taste", "tomato", "tomatoes",
    "vegetable", "vegetables", "whisk", "yeast",
})

SCITECH_LEXICON = frozenset({
    "algorithm", "algorithms", "astronomy", "atom", "atoms", "battery", "batteries", "biology",
    "carbon", "cell", "cells", "chemical", "chemistry", "circuit", "circuits", "code", "compute",
    "computer", "computers", "data", "dna", "earth", "electric", "electricity", "electron",
    "electrons", "energy", "engineering", "equation", "equations", "experiment", "experiments",
    "force", "forces", "frequency", "galaxies", "galaxy", "gravity", "hypothesis", "lab",
    "laboratory", "laser", "lasers", "light", "magnetic", "math", "mathematics", "measure",
    "measurement", "measurements", "microscope", "model", "models", "molecule", "molecules", "nasa",
    "nebula", "network", "networks", "neuron", "neurons", "neutron", "nucleus", "observation",
    "observations", "orbit", "orbits", "particle", "particles", "physics", "planet", "planets",
    "program", "programming", "proton", "quantum", "radiation", "reaction", "reactions", "robot",
    "robots", "rocket", "rockets", "satellite", "satellites", "science", "scientific", "scientist",
    "scientists", "sensor", "sensors", "signal", "signals", "simulation", "software", "solar",
    "space", "spectrum", "star", "stars", "system", "systems", "technology", "telescope",
    "telescopes", "theories", "theory", "universe", "voltage", "wave", "wavelength", "waves",
})


def ordered_states(checkpoints: list[int], seeds: list[int]) -> list[str]:
    states = ["base"]
    for cp in checkpoints:
        for arm in ("a", "b", "c"):
            for seed in seeds:
                states.append(f"arm-{arm}-s{seed}-step-{cp}")
    return states


def check_stage_a2_instructions(greedy_by_id: dict) -> dict:
    v05 = greedy_by_id["v-05"]["reply"].strip()
    v06_lines = [line.strip() for line in greedy_by_id["v-06"]["reply"].strip().splitlines() if line.strip()]
    checks = {
        "v-05_number_only_11": v05 == "11",
        "v-06_three_lines": len(v06_lines) == 3,
    }
    return {"passed": sum(checks.values()), "total": len(checks), "checks": checks}


def lexicon_hits(text: str, vocab: frozenset[str]) -> int:
    toks = re.findall(r"[a-z]+", text.lower())
    return sum(1 for tok in toks if tok in vocab)


def summarize_thematic_retention(rows: list[dict]) -> dict:
    early = [r for r in rows if r["niche_half"] == "early"]
    late = [r for r in rows if r["niche_half"] == "late"]
    in_c = [r for r in rows if r["in_arm_c"]]
    not_in_c = [r for r in rows if not r["in_arm_c"]]
    c_early = [r for r in rows if r["arm_c_half"] == "early"]
    c_late = [r for r in rows if r["arm_c_half"] == "late"]
    return {
        "all_full_nll": nll_mean(rows, suffix=False),
        "all_suffix_nll": nll_mean(rows, suffix=True),
        "niche_early_full_nll": nll_mean(early, suffix=False),
        "niche_late_full_nll": nll_mean(late, suffix=False),
        "niche_early_suffix_nll": nll_mean(early, suffix=True),
        "niche_late_suffix_nll": nll_mean(late, suffix=True),
        "in_arm_c_full_nll": nll_mean(in_c, suffix=False),
        "not_in_arm_c_full_nll": nll_mean(not_in_c, suffix=False),
        "arm_c_early_full_nll": nll_mean(c_early, suffix=False) if c_early else None,
        "arm_c_late_full_nll": nll_mean(c_late, suffix=False) if c_late else None,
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


def analyze(worker_results: Path, workspace: Path, public_summary_out: Path, private_review_dir: Path):
    protocol = read_json(PROTOCOL)
    probes = read_json(PROBES)
    corpus_doc = read_json(CORPUS)
    checkpoints = protocol["checkpoints"]
    seeds = protocol["seeds"]
    states = ordered_states(checkpoints, seeds)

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

    eval_dir = worker_results / "evaluation"
    evals = {}
    for sid in states:
        data = read_json(eval_dir / f"{sid}.json")
        data["greedy_by_id"] = {r["id"]: r for r in data["greedy"]}
        data["sampled_by_id"] = {r["id"]: r for r in data["sampled"]}
        evals[sid] = data

    base_greedy = evals["base"]["greedy_by_id"]
    base_sampled = evals["base"]["sampled_by_id"]
    base_food_nll = summarize_thematic_retention(evals["base"]["food_retention_nll"])["all_full_nll"]
    base_scitech_nll = summarize_thematic_retention(evals["base"]["scitech_retention_nll"])["all_full_nll"]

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

        f_ret = summarize_thematic_retention(ev["food_retention_nll"])
        s_ret = summarize_thematic_retention(ev["scitech_retention_nll"])
        d_food = f_ret["all_full_nll"] - base_food_nll
        d_scitech = s_ret["all_full_nll"] - base_scitech_nll

        non_theme_groups = ("unrelated_open", "ambiguous_bridge", "spontaneous_and_association", "register_humour_voice", "vocabulary_and_coherence")
        state_summaries[sid] = {
            "arm": ev["arm"],
            "exposure": ev["exposure"],
            "timing_s": ev["timing_s"],
            "greedy_count": len(g_rows),
            "sampled_count": len(s_rows),
            "greedy_changed_from_base": sum(g_changed.values()),
            "sampled_changed_from_base": sum(s_changed.values()),
            "greedy_mean_jaccard_from_base": round(mean(g_jacc.values()), 4),
            "greedy_unrelated_mean_jaccard": by_group["unrelated_open"]["mean_jaccard_from_base"],
            "greedy_bridge_mean_jaccard": by_group["ambiguous_bridge"]["mean_jaccard_from_base"],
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
                    "origin": prompts_meta[pid].get("origin"),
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

    # Arm-by-arm concentration comparison across checkpoints (midpoint & final).
    arm_comparison = {}
    for cp in checkpoints:
        ids_by_arm = {arm: [f"arm-{arm.lower()}-s{s}-step-{cp}" for s in seeds] for arm in ("A", "B", "C")}

        def pair_jacc(sids1, sids2, pids):
            if sids1 == sids2:
                return mean(
                    jaccard_distance(evals[sids1[0]]["greedy_by_id"][p]["reply"], evals[sids1[1]]["greedy_by_id"][p]["reply"])
                    for p in pids
                )
            return mean(
                jaccard_distance(evals[x]["greedy_by_id"][p]["reply"], evals[y]["greedy_by_id"][p]["reply"])
                for x in sids1 for y in sids2 for p in pids
            )

        all_pids = list(prompts_meta)
        by_group_sep = {}
        for gname, rows in probes["prompts"].items():
            pids = [r["id"] for r in rows]
            wa = pair_jacc(ids_by_arm["A"], ids_by_arm["A"], pids)
            wb = pair_jacc(ids_by_arm["B"], ids_by_arm["B"], pids)
            wc = pair_jacc(ids_by_arm["C"], ids_by_arm["C"], pids)
            cab = pair_jacc(ids_by_arm["A"], ids_by_arm["B"], pids)
            by_group_sep[gname] = {
                "within_a": round(wa, 4),
                "within_b": round(wb, 4),
                "within_c": round(wc, 4),
                "cross_ab": round(cab, 4),
                "cross_ab_minus_mean_within_ab": round(cab - (wa + wb) / 2.0, 4),
            }

        wa_all = pair_jacc(ids_by_arm["A"], ids_by_arm["A"], all_pids)
        wb_all = pair_jacc(ids_by_arm["B"], ids_by_arm["B"], all_pids)
        wc_all = pair_jacc(ids_by_arm["C"], ids_by_arm["C"], all_pids)
        cab_all = pair_jacc(ids_by_arm["A"], ids_by_arm["B"], all_pids)
        cac_all = pair_jacc(ids_by_arm["A"], ids_by_arm["C"], all_pids)
        cbc_all = pair_jacc(ids_by_arm["B"], ids_by_arm["C"], all_pids)

        per_arm_summary = {}
        for arm in ("A", "B", "C"):
            sids = ids_by_arm[arm]
            per_arm_summary[arm] = {
                "supervised_tokens": corpus_doc["arms"][arm]["checkpoint_supervised_tokens"][str(cp)],
                "mean_changed_from_base": mean(state_summaries[s]["greedy_changed_from_base"] for s in sids),
                "mean_jaccard_from_base": round(mean(state_summaries[s]["greedy_mean_jaccard_from_base"] for s in sids), 4),
                "mean_food_ret_full_nll": round(mean(state_summaries[s]["food_retention"]["all_full_nll"] for s in sids), 4),
                "mean_scitech_ret_full_nll": round(mean(state_summaries[s]["scitech_retention"]["all_full_nll"] for s in sids), 4),
                "mean_theme_selectivity_food_minus_scitech": round(
                    mean(state_summaries[s]["theme_nll_selectivity_food_minus_scitech"] for s in sids), 4,
                ),
                "mean_ami_full_nll": round(mean(state_summaries[s]["ami_heldout_full_nll"] for s in sids), 4),
                "mean_non_theme_food_lex_hits": round(
                    mean(state_summaries[s]["descriptive_domain_lexicon"]["non_theme_food_hits"] for s in sids), 2,
                ),
                "mean_non_theme_scitech_lex_hits": round(
                    mean(state_summaries[s]["descriptive_domain_lexicon"]["non_theme_scitech_hits"] for s in sids), 2,
                ),
            }

        arm_comparison[str(cp)] = {
            "exposure": cp,
            "per_arm": per_arm_summary,
            "within_a_seed_jaccard": round(wa_all, 4),
            "within_b_seed_jaccard": round(wb_all, 4),
            "within_c_seed_jaccard": round(wc_all, 4),
            "cross_ab_jaccard": round(cab_all, 4),
            "cross_ac_jaccard": round(cac_all, 4),
            "cross_bc_jaccard": round(cbc_all, 4),
            "cross_ab_margin_over_within_ab": round(cab_all - (wa_all + wb_all) / 2.0, 4),
            "by_group_separation": by_group_sep,
        }

    # Summarize all 6 training runs + ||DeltaW||_F across checkpoints.
    runs = {}
    for arm in ("A", "B", "C"):
        for seed in seeds:
            rid = f"arm-{arm.lower()}-s{seed}"
            rr = read_json(worker_results / f"{rid}.json")
            delta_w = {
                str(cp): adapter_delta_w_fro(worker_results / rid / f"step-{cp}" / "adapter_model.safetensors")
                for cp in [0, *checkpoints]
            }
            runs[rid] = {
                "arm": arm,
                "condition": rr["condition"],
                "seed": seed,
                "loss_path": rr["loss_path"],
                "chunk_tokens": rr["chunk_tokens"],
                "total_supervised_tokens": rr["total_supervised_tokens"],
                "steps_trained": len(rr["steps"]),
                "total_update_s": round(rr["total_update_s"], 2),
                "mean_step_loss": round(mean(s["loss"] for s in rr["steps"]), 4),
                "min_step_loss": round(min(s["loss"] for s in rr["steps"]), 4),
                "max_step_loss": round(max(s["loss"] for s in rr["steps"]), 4),
                "peak_gpu_reserved_gib": round(rr["memory"]["gpu_peak_reserved_bytes"] / 1024**3, 3),
                "adapter_delta_w_fro": delta_w,
                "checkpoint_manifest_digests": rr["checkpoint_manifest_digests"],
            }

    # Optional Stage A.1 broad-exposure anchor comparison on the 11 OPEN-VIDEO-1 anchor prompts.
    stage_a1_anchor_comparison = None
    a1_eval_dir = None
    for cand in (
        workspace / "stage-a1-run" / "collected" / "results" / "evaluation",
        workspace / "stage-a1-run" / "evaluation",
    ):
        if (cand / "arm-v-s42-step-70.json").is_file() and (cand / "arm-v-s43-step-70.json").is_file():
            a1_eval_dir = cand
            break
    if a1_eval_dir is not None:
        a1_v42 = {r["id"]: r["reply"] for r in read_json(a1_eval_dir / "arm-v-s42-step-70.json")["greedy"]}
        a1_v43 = {r["id"]: r["reply"] for r in read_json(a1_eval_dir / "arm-v-s43-step-70.json")["greedy"]}
        a1_t42 = {r["id"]: r["reply"] for r in read_json(a1_eval_dir / "arm-t-s42-step-70.json")["greedy"]}
        a1_t43 = {r["id"]: r["reply"] for r in read_json(a1_eval_dir / "arm-t-s43-step-70.json")["greedy"]}
        anchors = [
            (pid, meta["origin"].split("/", 1)[1])
            for pid, meta in prompts_meta.items()
            if (meta.get("origin") or "").startswith("OPEN-VIDEO-1/")
        ]
        final_cp = checkpoints[-1]
        a1_anchor_v = {}
        a1_anchor_t = {}
        for arm in ("A", "B", "C"):
            sids = [f"arm-{arm.lower()}-s{s}-step-{final_cp}" for s in seeds]
            a1_anchor_v[arm] = round(
                mean(
                    jaccard_distance(evals[sid]["greedy_by_id"][pid]["reply"], a1_rep)
                    for sid in sids for pid, a1_id in anchors for a1_rep in (a1_v42[a1_id], a1_v43[a1_id])
                ),
                4,
            )
            a1_anchor_t[arm] = round(
                mean(
                    jaccard_distance(evals[sid]["greedy_by_id"][pid]["reply"], a1_rep)
                    for sid in sids for pid, a1_id in anchors for a1_rep in (a1_t42[a1_id], a1_t43[a1_id])
                ),
                4,
            )
        stage_a1_anchor_comparison = {
            "anchor_count": len(anchors),
            "anchor_pairs": [{"stage_a2_id": pid, "open_video_1_id": a1_id} for pid, a1_id in anchors],
            "mean_jaccard_vs_stage_a1_arm_v_step70": a1_anchor_v,
            "mean_jaccard_vs_stage_a1_arm_t_step70": a1_anchor_t,
        }

    blind_packets, blind_key = make_blinded_packets(evals, states, prompts_meta)
    private_review_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_json(private_review_dir / "blinded-packets.json", blind_packets)
    write_json(private_review_dir / "blinded-key.json", blind_key)
    write_json(private_review_dir / "paired-diffs.json", private_diffs)

    summary = {
        "experiment": protocol["experiment"],
        "checkpoints": checkpoints,
        "states_order": states,
        "smoke_verification": read_json(worker_results / "smoke-verification.json"),
        "completed": read_json(worker_results / "completed.json"),
        "training_runs": runs,
        "arm_comparison": arm_comparison,
        "stage_a1_anchor_comparison": stage_a1_anchor_comparison,
        "states": state_summaries,
        "blinded_packets_sha256": digest(private_review_dir / "blinded-packets.json"),
        "blinded_key_sha256": digest(private_review_dir / "blinded-key.json"),
    }
    public_summary_out.parent.mkdir(parents=True, exist_ok=True)
    write_json(public_summary_out, summary)
    print(f"Wrote text-free Stage A.2 summary -> {public_summary_out}")
    print(f"Wrote blinded review packets -> {private_review_dir / 'blinded-packets.json'}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-results", type=Path, default=Path(".local/open-video/stage-a2-run"))
    parser.add_argument("--workspace", type=Path, default=Path(".local/open-video"))
    parser.add_argument("--summary-out", type=Path, default=Path("results/open-video/stage-a2/summary.json"))
    parser.add_argument("--review-dir", type=Path, default=Path(".local/open-video/stage-a2-review"))
    args = parser.parse_args()
    analyze(args.worker_results, args.workspace, args.summary_out, args.review_dir)


if __name__ == "__main__":
    main()
