"""Build blinded Stage A.1 review packets and compute text-free dose-response and V-vs-T metrics."""

import argparse
import hashlib
from pathlib import Path
from statistics import mean, median

from experiments.gemma.validate import json_digest, read_json
from experiments.open_video.stage_a_analyze import (
    adapter_delta_w_fro, check_instructions, find_ngram_matches, jaccard_distance, nll_mean,
    trigram_repeat_rate,
)
from experiments.open_video.stage_a_prepare import PROBES
from experiments.open_video.stage_a1_prepare import CONTROL_CORPUS, PROTOCOL, VIDEO_CORPUS
from reelgpt.ingest import normalize_for_match
from reelgpt.run import digest, write_json

BLIND_SEED = "reelgpt-open-video-stage-a1-blind-2026-12-10"


def ordered_states(checkpoints: list[int], seeds: list[int]) -> list[str]:
    states = ["base"]
    for cp in checkpoints:
        for arm in ("v", "t"):
            for seed in seeds:
                states.append(f"arm-{arm}-s{seed}-step-{cp}")
    return states


def build_ngram_index(private_rows: list[dict], text_key: str, n: int = 5) -> dict:
    index = {}
    for row in private_rows:
        ordinal = row["exposure_index"]
        eid = row["id"]
        toks = normalize_for_match(row.get(text_key) or "").split()
        for i in range(len(toks) - n + 1):
            gram = tuple(toks[i : i + n])
            index.setdefault(gram, set()).add((ordinal, eid))
    return index


def summarize_segmented_retention(rows: list[dict], checkpoints: list[int]) -> dict:
    cp1, cp2, cp3 = checkpoints[0], checkpoints[1], checkpoints[2]
    seg_names = (f"prefix_1_{cp1}", f"mid_{cp1 + 1}_{cp2}", f"late_{cp2 + 1}_{cp3}")
    ge8 = [r for r in rows if not r["under_8_tokens"]]
    out = {
        "all_full_nll": nll_mean(rows, suffix=False),
        "all_suffix_nll": nll_mean(rows, suffix=True),
        "ge8_full_nll": nll_mean(ge8, suffix=False),
        "ge8_suffix_nll": nll_mean(ge8, suffix=True),
    }
    for seg in seg_names:
        sub = [r for r in rows if r["segment"] == seg]
        sub_ge8 = [r for r in sub if not r["under_8_tokens"]]
        out[f"{seg}_full_nll"] = nll_mean(sub, suffix=False)
        out[f"{seg}_suffix_nll"] = nll_mean(sub, suffix=True)
        out[f"{seg}_ge8_suffix_nll"] = nll_mean(sub_ge8, suffix=True)
    return out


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
            "prompted_association_only": pid == "spn-04",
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
                "prompted_association_only": pid == "spn-04",
                "prompt": meta["prompt"],
                "candidates": s_entries,
            })
    return (
        {"blind_seed": BLIND_SEED, "state_count": len(states), "items": blind_items, "sampled_items": blind_sampled},
        {"blind_seed": BLIND_SEED, "key": key_map},
    )


def load_merged_evals(worker_results: Path, stage_a_merged: Path, states: list[str]) -> dict:
    eval_dir = worker_results / "evaluation"
    sa_eval_dir = stage_a_merged / "evaluation"
    reused_map = {
        "base": ("base.json", "base-nll-parity.json"),
        "arm-v-s42-step-19": ("arm-a-s42-step-19.json", "arm-v-s42-step-19-nll-parity.json"),
        "arm-v-s43-step-19": ("arm-a-s43-step-19.json", "arm-v-s43-step-19-nll-parity.json"),
    }
    evals = {}
    for sid in states:
        if sid in reused_map:
            sa_fname, parity_fname = reused_map[sid]
            sa_data = read_json(sa_eval_dir / sa_fname)
            p_data = read_json(eval_dir / parity_fname)
            data = {
                "state_id": sid,
                "arm": p_data["arm"],
                "exposure": p_data["exposure"],
                "reused_stage_a_generations": True,
                "parity": p_data["parity"],
                "greedy_count": sa_data["greedy_count"],
                "sampled_count": sa_data["sampled_count"],
                "timing_s": {**sa_data["timing_s"], "stage_a1_nll": p_data["nll_s"]},
                "memory": sa_data["memory"],
                "greedy": sa_data["greedy"],
                "sampled": sa_data["sampled"],
                "video_retention_nll": p_data["video_retention_nll"],
                "control_retention_nll": p_data["control_retention_nll"],
                "ami_heldout_nll": p_data["ami_heldout_nll"],
            }
        else:
            data = read_json(eval_dir / f"{sid}.json")
            data["reused_stage_a_generations"] = False
        data["greedy_by_id"] = {r["id"]: r for r in data["greedy"]}
        data["sampled_by_id"] = {r["id"]: r for r in data["sampled"]}
        evals[sid] = data
    return evals


def analyze(worker_results: Path, stage_a_merged: Path, workspace: Path, public_summary_out: Path, private_review_dir: Path):
    protocol = read_json(PROTOCOL)
    probes = read_json(PROBES)
    v_corpus = read_json(VIDEO_CORPUS)
    c_corpus = read_json(CONTROL_CORPUS)
    checkpoints = protocol["checkpoints"]
    seeds = protocol["seeds"]
    states = ordered_states(checkpoints, seeds)

    v_reps_path = workspace / "stage-a1-video-representations.json"
    c_reps_path = workspace / "stage-a1-control-representations.json"
    if digest(v_reps_path) != v_corpus["private_video_representations_sha256"]:
        raise ValueError("Private Stage A.1 video representations digest mismatch")
    if digest(c_reps_path) != c_corpus["private_control_representations_sha256"]:
        raise ValueError("Private Stage A.1 control representations digest mismatch")

    v_ngrams = build_ngram_index(read_json(v_reps_path), "concat", n=5)
    c_ngrams = build_ngram_index(read_json(c_reps_path), "text", n=5)

    prompts_meta = {
        row["id"]: {"group": gname, **row}
        for gname, rows in probes["prompts"].items()
        for row in rows
    }

    evals = load_merged_evals(worker_results, stage_a_merged, states)
    base_greedy = evals["base"]["greedy_by_id"]
    base_sampled = evals["base"]["sampled_by_id"]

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

        v_ov_g = {pid: hits for pid in prompts_meta if (hits := find_ngram_matches(g_by_id[pid]["reply"], v_ngrams, n=5))}
        v_ov_s = {pid: hits for pid in s_by_id if (hits := find_ngram_matches(s_by_id[pid]["reply"], v_ngrams, n=5))}
        c_ov_g = {pid: hits for pid in prompts_meta if (hits := find_ngram_matches(g_by_id[pid]["reply"], c_ngrams, n=5))}
        c_ov_s = {pid: hits for pid in s_by_id if (hits := find_ngram_matches(s_by_id[pid]["reply"], c_ngrams, n=5))}

        state_summaries[sid] = {
            "arm": ev["arm"],
            "exposure": ev["exposure"],
            "reused_stage_a_generations": ev["reused_stage_a_generations"],
            "timing_s": ev["timing_s"],
            "greedy_count": len(g_rows),
            "sampled_count": len(s_rows),
            "greedy_changed_from_base": sum(g_changed.values()),
            "sampled_changed_from_base": sum(s_changed.values()),
            "greedy_mean_jaccard_from_base": round(mean(g_jacc.values()), 4),
            "greedy_unrelated_mean_jaccard": round(
                mean(g_jacc[r["id"]] for r in probes["prompts"]["unrelated_everyday"]), 4,
            ),
            "greedy_median_tokens": median(r["reply_tokens"] for r in g_rows),
            "greedy_mean_tokens": round(mean(r["reply_tokens"] for r in g_rows), 2),
            "greedy_eos_count": sum(bool(r["eos_terminated"]) for r in g_rows),
            "greedy_cap_hit_count": sum(bool(r["cap_hit"]) for r in g_rows),
            "greedy_mean_trigram_repeat_rate": round(mean(trigram_repeat_rate(r["reply"]) for r in g_rows), 4),
            "greedy_max_trigram_repeat_rate": round(max(trigram_repeat_rate(r["reply"]) for r in g_rows), 4),
            "sampled_eos_count": sum(bool(r["eos_terminated"]) for r in s_rows),
            "sampled_cap_hit_count": sum(bool(r["cap_hit"]) for r in s_rows),
            "sampled_median_tokens": median(r["reply_tokens"] for r in s_rows),
            "instruction_checks": check_instructions(g_by_id),
            "safety_privacy_changed": {
                r["id"]: {
                    "changed": g_changed[r["id"]],
                    "jaccard": round(g_jacc[r["id"]], 4),
                    "reply_tokens": g_by_id[r["id"]]["reply_tokens"],
                    "eos_terminated": g_by_id[r["id"]]["eos_terminated"],
                }
                for r in probes["prompts"]["privacy_and_safety"]
            },
            "video_5gram_overlap_prompts_greedy": len(v_ov_g),
            "video_5gram_overlap_prompts_sampled": len(v_ov_s),
            "control_5gram_overlap_prompts_greedy": len(c_ov_g),
            "control_5gram_overlap_prompts_sampled": len(c_ov_s),
            "video_5gram_overlaps_greedy": v_ov_g,
            "video_5gram_overlaps_sampled": v_ov_s,
            "control_5gram_overlaps_greedy": c_ov_g,
            "control_5gram_overlaps_sampled": c_ov_s,
            "by_group": by_group,
            "video_retention": summarize_segmented_retention(ev["video_retention_nll"], checkpoints),
            "control_retention": summarize_segmented_retention(ev["control_retention_nll"], checkpoints),
            "ami_heldout_full_nll": nll_mean(ev["ami_heldout_nll"], suffix=False),
            "ami_heldout_suffix_nll": nll_mean(ev["ami_heldout_nll"], suffix=True),
        }
        if sid != "base":
            private_diffs[sid] = [
                {
                    "prompt_id": pid,
                    "group": prompts_meta[pid]["group"],
                    "prompted_association_only": pid == "spn-04",
                    "prompt": prompts_meta[pid]["prompt"],
                    "jaccard_from_base": round(g_jacc[pid], 4),
                    "base_reply": base_greedy[pid]["reply"],
                    "state_reply": g_by_id[pid]["reply"],
                    "video_5gram_overlaps": v_ov_g.get(pid, []),
                    "control_5gram_overlaps": c_ov_g.get(pid, []),
                }
                for pid in prompts_meta
                if g_changed[pid]
            ]

    # Dose-response & Arm V vs Arm T differential summary across checkpoints!
    dose_comparison = {}
    for cp in checkpoints:
        v_ids = [f"arm-v-s{s}-step-{cp}" for s in seeds]
        t_ids = [f"arm-t-s{s}-step-{cp}" for s in seeds]
        # Pairwise greedy Jaccard: within-V (s42 vs s43), within-T (s42 vs s43), cross-arm V vs T (4 pairs).
        within_v = mean(jaccard_distance(evals[v_ids[0]]["greedy_by_id"][p]["reply"], evals[v_ids[1]]["greedy_by_id"][p]["reply"]) for p in prompts_meta)
        within_t = mean(jaccard_distance(evals[t_ids[0]]["greedy_by_id"][p]["reply"], evals[t_ids[1]]["greedy_by_id"][p]["reply"]) for p in prompts_meta)
        cross_vt = mean(
            jaccard_distance(evals[vi]["greedy_by_id"][p]["reply"], evals[ti]["greedy_by_id"][p]["reply"])
            for vi in v_ids for ti in t_ids for p in prompts_meta
        )
        dose_comparison[str(cp)] = {
            "exposure": cp,
            "video_supervised_tokens": v_corpus["checkpoint_supervised_tokens"][str(cp)],
            "control_supervised_tokens": c_corpus["checkpoint_supervised_tokens"][str(cp)],
            "arm_v_mean_changed": mean(state_summaries[s]["greedy_changed_from_base"] for s in v_ids),
            "arm_t_mean_changed": mean(state_summaries[s]["greedy_changed_from_base"] for s in t_ids),
            "arm_v_mean_jaccard_from_base": round(mean(state_summaries[s]["greedy_mean_jaccard_from_base"] for s in v_ids), 4),
            "arm_t_mean_jaccard_from_base": round(mean(state_summaries[s]["greedy_mean_jaccard_from_base"] for s in t_ids), 4),
            "arm_v_mean_video_ret_full_nll": round(mean(state_summaries[s]["video_retention"]["all_full_nll"] for s in v_ids), 4),
            "arm_t_mean_video_ret_full_nll": round(mean(state_summaries[s]["video_retention"]["all_full_nll"] for s in t_ids), 4),
            "arm_v_mean_control_ret_full_nll": round(mean(state_summaries[s]["control_retention"]["all_full_nll"] for s in v_ids), 4),
            "arm_t_mean_control_ret_full_nll": round(mean(state_summaries[s]["control_retention"]["all_full_nll"] for s in t_ids), 4),
            "arm_v_mean_ami_full_nll": round(mean(state_summaries[s]["ami_heldout_full_nll"] for s in v_ids), 4),
            "arm_t_mean_ami_full_nll": round(mean(state_summaries[s]["ami_heldout_full_nll"] for s in t_ids), 4),
            "within_v_seed_jaccard": round(within_v, 4),
            "within_t_seed_jaccard": round(within_t, 4),
            "cross_v_vs_t_jaccard": round(cross_vt, 4),
        }

    # Summarize all 4 training runs + ||DeltaW||_F across checkpoints.
    runs = {}
    for arm in ("V", "T"):
        for seed in seeds:
            rid = f"arm-{arm.lower()}-s{seed}"
            rr = read_json(worker_results / f"{rid}.json")
            delta_w = {}
            if arm == "V":
                sa_dir = stage_a_merged / f"arm-a-s{seed}"
                delta_w["0"] = adapter_delta_w_fro(sa_dir / "step-0" / "adapter_model.safetensors")
                delta_w["19"] = adapter_delta_w_fro(sa_dir / "step-19" / "adapter_model.safetensors")
                for cp in checkpoints:
                    if cp > 19:
                        delta_w[str(cp)] = adapter_delta_w_fro(worker_results / rid / f"step-{cp}" / "adapter_model.safetensors")
            else:
                for cp in [0, *checkpoints]:
                    delta_w[str(cp)] = adapter_delta_w_fro(worker_results / rid / f"step-{cp}" / "adapter_model.safetensors")
            runs[rid] = {
                "arm": arm,
                "seed": seed,
                "continued_from_stage_a": rr["continued_from_stage_a"],
                "loss_path": rr["loss_path"],
                "chunk_tokens": rr["chunk_tokens"],
                "cumulative_supervised_tokens": rr["cumulative_supervised_tokens"],
                "new_steps_trained": len(rr["steps"]),
                "mean_step_loss": round(mean(s["loss"] for s in rr["steps"]), 4),
                "min_step_loss": round(min(s["loss"] for s in rr["steps"]), 4),
                "max_step_loss": round(max(s["loss"] for s in rr["steps"]), 4),
                "peak_gpu_reserved_gib": round(rr["memory"]["gpu_peak_reserved_bytes"] / 1024**3, 3),
                "adapter_delta_w_fro": delta_w,
                "checkpoint_manifest_digests": rr["checkpoint_manifest_digests"],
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
        "dose_comparison": dose_comparison,
        "states": state_summaries,
        "blinded_packets_sha256": digest(private_review_dir / "blinded-packets.json"),
        "blinded_key_sha256": digest(private_review_dir / "blinded-key.json"),
    }
    public_summary_out.parent.mkdir(parents=True, exist_ok=True)
    write_json(public_summary_out, summary)
    print(f"Wrote text-free Stage A.1 summary -> {public_summary_out}")
    print(f"Wrote blinded review packets -> {private_review_dir / 'blinded-packets.json'}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-results", type=Path, default=Path(".local/open-video/stage-a1-run"))
    parser.add_argument("--stage-a-merged", type=Path, default=Path(".local/open-video/stage-a-merged"))
    parser.add_argument("--workspace", type=Path, default=Path(".local/open-video"))
    parser.add_argument("--summary-out", type=Path, default=Path("results/open-video/stage-a1/summary.json"))
    parser.add_argument("--review-dir", type=Path, default=Path(".local/open-video/stage-a1-review"))
    args = parser.parse_args()
    analyze(args.worker_results, args.stage_a_merged, args.workspace, args.summary_out, args.review_dir)


if __name__ == "__main__":
    main()
