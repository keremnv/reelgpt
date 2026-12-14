"""Build strictly blinded Stage B.2 review packets and compute text-free 16-trajectory 1T + MT metrics."""

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import re
from statistics import mean, median

from experiments.gemma.validate import json_digest, read_json
from experiments.open_video.stage_a_analyze import (
    find_ngram_matches, jaccard_distance, nll_mean, trigram_repeat_rate,
)
from experiments.open_video.stage_a1_analyze import build_ngram_index
from experiments.open_video.stage_a2_analyze import (
    FOOD_LEXICON, SCITECH_LEXICON, check_stage_a2_instructions, lexicon_hits,
)
from experiments.open_video.stage_a2_prepare import PROBES
from experiments.open_video.stage_b1_analyze import count_assistant_markers
from experiments.open_video.stage_b2_prepare import CORPUS, MT_PROBES, PROTOCOL
from reelgpt.run import digest, write_json

BLIND_SEED = "reelgpt-open-video-stage-b2-blind-2026-12-12"
NON_THEME_1T_GROUPS = (
    "unrelated_open",
    "ambiguous_bridge",
    "spontaneous_and_association",
    "register_humour_voice",
    "vocabulary_and_coherence",
)
ARCH_CONTRASTS = [
    ("B0_vs_B0r24_attn_rank_4_vs_24", "B0", "B0r24"),
    ("B0_vs_B5a_add_final4_mlp", "B0", "B5a"),
    ("B0r24_vs_B5a_param_matched_attn_vs_mlp", "B0r24", "B5a"),
    ("B5a_vs_B5b_local_mlp_vs_all35", "B5a", "B5b"),
    ("B0_vs_B5b_baseline_vs_all35", "B0", "B5b"),
]
WORD_RE = re.compile(r"[a-z0-9']+")


def ngrams_set(text: str, n: int = 3) -> set[tuple[str, ...]]:
    toks = WORD_RE.findall(text.lower())
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def cross_turn_ngram_overlap(turns: list[dict], n: int = 3) -> float:
    """Mean Jaccard overlap of n-grams across distinct turns within one 4-turn session (self-repetition guard)."""
    sets = [ngrams_set(t["reply"], n=n) for t in turns]
    pairs = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            u = sets[i] | sets[j]
            pairs.append(len(sets[i] & sets[j]) / len(u) if u else 0.0)
    return round(mean(pairs), 4) if pairs else 0.0


def summarize_b2_retention(rows: list[dict]) -> dict:
    prefix = [r for r in rows if r.get("segment") == "prefix_1_32" or r["niche_ordinal"] <= 32]
    append = [r for r in rows if r.get("segment") == "append_33_64" or r["niche_ordinal"] > 32]
    early_app = [r for r in append if r["niche_ordinal"] <= 48]
    late_app = [r for r in append if r["niche_ordinal"] > 48]
    return {
        "all_64_full_nll": nll_mean(rows, suffix=False),
        "all_64_suffix_nll": nll_mean(rows, suffix=True),
        "prefix_1_32_full_nll": nll_mean(prefix, suffix=False),
        "prefix_1_32_suffix_nll": nll_mean(prefix, suffix=True),
        "append_33_64_full_nll": nll_mean(append, suffix=False),
        "append_33_64_suffix_nll": nll_mean(append, suffix=True),
        "append_33_48_full_nll": nll_mean(early_app, suffix=False),
        "append_49_64_full_nll": nll_mean(late_app, suffix=False),
    }


def load_all_worker_artifacts(
    worker_dirs: dict[str, Path],
    stage_a2_results: Path,
    stage_b1_results: Path,
    protocol: dict,
    base_eval_dir: Path | None = None,
):
    """Merge all 33 single-turn states, 33 multi-turn states, and 16 training trajectories across w1..w4."""
    reused_1t_source = {
        "base": stage_a2_results / "evaluation" / "base.json",
        "food-b0-s42-step-32": stage_a2_results / "evaluation" / "arm-a-s42-step-32.json",
        "food-b0-s43-step-32": stage_a2_results / "evaluation" / "arm-a-s43-step-32.json",
        "scitech-b0-s42-step-32": stage_a2_results / "evaluation" / "arm-b-s42-step-32.json",
        "scitech-b0-s43-step-32": stage_a2_results / "evaluation" / "arm-b-s43-step-32.json",
        "food-b5a-s42-step-32": stage_b1_results / "evaluation" / "b5a-s42-step-32.json",
        "food-b5a-s43-step-32": stage_b1_results / "evaluation" / "b5a-s43-step-32.json",
        "food-b5b-s42-step-32": stage_b1_results / "evaluation" / "b5b-s42-step-32.json",
        "food-b5b-s43-step-32": stage_b1_results / "evaluation" / "b5b-s43-step-32.json",
    }

    worker_completed = {}
    eval_1t = {}
    eval_mt = {}
    train_reports = {}
    state_worker = {}

    for wid in ("w1", "w2", "w3", "w4"):
        res_dir = worker_dirs[wid] / "collected" / "results"
        ev_dir = res_dir / "evaluation"
        comp = read_json(res_dir / "completed.json")
        worker_completed[wid] = comp
        wplan = protocol["workers"][wid]

        for rspec in wplan["runs"]:
            rid = rspec["run_id"]
            train_reports[rid] = {
                "worker_id": wid,
                "report": read_json(res_dir / f"{rid}.json"),
                "results_dir": res_dir,
            }

        if wplan["eval_base_mt"] or (base_eval_dir and wid == "w1"):
            baseline = base_eval_dir or ev_dir
            p_doc = read_json(baseline / "base-nll-parity.json")
            src_1t = read_json(reused_1t_source["base"])
            eval_1t["base"] = {
                "state_id": "base",
                "theme": None,
                "arm": "base",
                "seed": None,
                "exposure": 0,
                "reused_1t": True,
                "parity": p_doc["parity"],
                "greedy": src_1t["greedy"],
                "sampled": src_1t["sampled"],
                "greedy_by_id": {r["id"]: r for r in src_1t["greedy"]},
                "sampled_by_id": {r["id"]: r for r in src_1t["sampled"]},
                "food_retention_nll": p_doc["food_retention_nll"],
                "scitech_retention_nll": p_doc["scitech_retention_nll"],
                "ami_heldout_nll": p_doc["ami_heldout_nll"],
                "timing_s": {**src_1t["timing_s"], "b2_64_nll_s": p_doc["nll_s"]},
            }
            eval_mt["base"] = read_json(baseline / "base-multiturn.json")
            state_worker["base"] = "b2-w1" if base_eval_dir else wid

        for rid in wplan["reused_step32_evals"]:
            sid = f"{rid}-step-32"
            p_doc = read_json(ev_dir / f"{sid}-nll-parity.json")
            src_1t = read_json(reused_1t_source[sid])
            eval_1t[sid] = {
                "state_id": sid,
                "theme": p_doc["theme"],
                "arm": p_doc["arm"],
                "seed": p_doc["seed"],
                "exposure": 32,
                "reused_1t": True,
                "parity": p_doc["parity"],
                "greedy": src_1t["greedy"],
                "sampled": src_1t["sampled"],
                "greedy_by_id": {r["id"]: r for r in src_1t["greedy"]},
                "sampled_by_id": {r["id"]: r for r in src_1t["sampled"]},
                "food_retention_nll": p_doc["food_retention_nll"],
                "scitech_retention_nll": p_doc["scitech_retention_nll"],
                "ami_heldout_nll": p_doc["ami_heldout_nll"],
                "timing_s": {**src_1t["timing_s"], "b2_64_nll_s": p_doc["nll_s"]},
            }
            eval_mt[sid] = read_json(ev_dir / f"{sid}-multiturn.json")
            state_worker[sid] = wid

        for sid in comp["new_1t_states_completed"]:
            doc = read_json(ev_dir / f"{sid}.json")
            doc["reused_1t"] = False
            doc["greedy_by_id"] = {r["id"]: r for r in doc["greedy"]}
            doc["sampled_by_id"] = {r["id"]: r for r in doc["sampled"]}
            eval_1t[sid] = doc
            eval_mt[sid] = read_json(ev_dir / f"{sid}-multiturn.json")
            state_worker[sid] = wid

    # Canonical deterministic ordering of all 33 states.
    ordered_states = ["base"]
    for theme in ("food", "scitech"):
        for arm in protocol["arms"]:
            for seed in protocol["seeds"]:
                for step in (32, 64):
                    sid = f"{theme}-{arm.lower()}-s{seed}-step-{step}"
                    if sid in eval_1t:
                        ordered_states.append(sid)

    return ordered_states, eval_1t, eval_mt, train_reports, worker_completed, state_worker


def build_blinded_packets(
    ordered_states: list[str],
    eval_1t: dict,
    eval_mt: dict,
    prompts_meta: dict,
    mt_sessions_meta: dict,
    review_dir: Path,
):
    """Write strictly blinded 1T@64, MT@32, MT@64, and paired @32->@64 packets + separate key file."""
    states_32 = ["base"] + [s for s in ordered_states if s.endswith("-step-32")]
    states_64 = ["base"] + [s for s in ordered_states if s.endswith("-step-64")]
    trajectories = sorted({s.rsplit("-step-", 1)[0] for s in ordered_states if s != "base"})

    key_1t_64 = {}
    items_1t_64 = []
    sampled_1t_64 = []
    for pid, meta in prompts_meta.items():
        ranked = sorted(states_64, key=lambda sid: json_digest([BLIND_SEED, "1t64", pid, sid]))
        labels = [f"Candidate-{chr(ord('A') + i)}" for i in range(len(ranked))]
        key_1t_64[pid] = dict(zip(labels, ranked, strict=True))
        items_1t_64.append({
            "prompt_id": pid,
            "group": meta["group"],
            "prompted_association_only": bool(meta.get("prompted_association_only", False)),
            "prompt": meta["prompt"],
            "candidates": [
                {
                    "label": lbl,
                    "reply": eval_1t[sid]["greedy_by_id"][pid]["reply"],
                    "reply_tokens": eval_1t[sid]["greedy_by_id"][pid]["reply_tokens"],
                    "eos_terminated": eval_1t[sid]["greedy_by_id"][pid]["eos_terminated"],
                    "cap_hit": eval_1t[sid]["greedy_by_id"][pid]["cap_hit"],
                }
                for lbl, sid in zip(labels, ranked, strict=True)
            ],
        })
        if meta.get("sample"):
            sampled_1t_64.append({
                "prompt_id": pid,
                "group": meta["group"],
                "prompted_association_only": bool(meta.get("prompted_association_only", False)),
                "prompt": meta["prompt"],
                "candidates": [
                    {
                        "label": lbl,
                        "reply": eval_1t[sid]["sampled_by_id"][pid]["reply"],
                        "reply_tokens": eval_1t[sid]["sampled_by_id"][pid]["reply_tokens"],
                        "eos_terminated": eval_1t[sid]["sampled_by_id"][pid]["eos_terminated"],
                        "cap_hit": eval_1t[sid]["sampled_by_id"][pid]["cap_hit"],
                    }
                    for lbl, sid in zip(labels, ranked, strict=True)
                ],
            })

    def make_mt_packet(tag: str, state_list: list[str]):
        kmap = {}
        g_sessions = []
        s_sessions = []
        for sess_id, smeta in mt_sessions_meta.items():
            ranked = sorted(state_list, key=lambda sid: json_digest([BLIND_SEED, tag, sess_id, sid]))
            labels = [f"Candidate-{chr(ord('A') + i)}" for i in range(len(ranked))]
            kmap[sess_id] = dict(zip(labels, ranked, strict=True))

            def extract_turns(sid: str, sampled: bool):
                key = "sampled_sessions" if sampled else "greedy_sessions"
                by_s = {s["id"]: s for s in eval_mt[sid][key]}
                return [
                    {
                        "turn": t["turn"],
                        "user_prompt": t["user_prompt"],
                        "reply": t["reply"],
                        "reply_tokens": t["reply_tokens"],
                        "eos_terminated": t["eos_terminated"],
                        "cap_hit": t["cap_hit"],
                    }
                    for t in by_s[sess_id]["turns"]
                ]

            g_sessions.append({
                "session_id": sess_id,
                "family": smeta["family"],
                "title": smeta["title"],
                "prompted_association_only": bool(smeta.get("prompted_association_only", False)),
                "candidates": [
                    {"label": lbl, "turns": extract_turns(sid, False)}
                    for lbl, sid in zip(labels, ranked, strict=True)
                ],
            })
            if smeta.get("sample"):
                s_sessions.append({
                    "session_id": sess_id,
                    "family": smeta["family"],
                    "title": smeta["title"],
                    "prompted_association_only": bool(smeta.get("prompted_association_only", False)),
                    "candidates": [
                        {"label": lbl, "turns": extract_turns(sid, True)}
                        for lbl, sid in zip(labels, ranked, strict=True)
                    ],
                })
        return {
            "blind_seed": BLIND_SEED,
            "tag": tag,
            "state_count": len(state_list),
            "greedy_sessions": g_sessions,
            "sampled_sessions": s_sessions,
        }, kmap

    pkt_mt_32, key_mt_32 = make_mt_packet("mt32", states_32)
    pkt_mt_64, key_mt_64 = make_mt_packet("mt64", states_64)

    # Paired @32 -> @64 developmental packet (blinded Trajectory-01..16 per session).
    key_dev = {}
    dev_sessions = []
    for sess_id, smeta in mt_sessions_meta.items():
        ranked_t = sorted(trajectories, key=lambda tid: json_digest([BLIND_SEED, "mtdev", sess_id, tid]))
        labels_t = [f"Trajectory-{i + 1:02d}" for i in range(len(ranked_t))]
        key_dev[sess_id] = dict(zip(labels_t, ranked_t, strict=True))
        cands = []
        for lbl, tid in zip(labels_t, ranked_t, strict=True):
            s32 = {s["id"]: s for s in eval_mt[f"{tid}-step-32"]["greedy_sessions"]}[sess_id]["turns"]
            s64 = {s["id"]: s for s in eval_mt[f"{tid}-step-64"]["greedy_sessions"]}[sess_id]["turns"]
            cands.append({
                "label": lbl,
                "step_32_turns": [{"turn": t["turn"], "reply": t["reply"]} for t in s32],
                "step_64_turns": [{"turn": t["turn"], "reply": t["reply"]} for t in s64],
            })
        dev_sessions.append({
            "session_id": sess_id,
            "family": smeta["family"],
            "title": smeta["title"],
            "prompted_association_only": bool(smeta.get("prompted_association_only", False)),
            "trajectories": cands,
        })

    review_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    p1 = review_dir / "blinded-1t-step64.json"
    p2 = review_dir / "blinded-mt-step32.json"
    p3 = review_dir / "blinded-mt-step64.json"
    p4 = review_dir / "blinded-mt-developmental.json"
    pk = review_dir / "blinded-key.json"

    write_json(p1, {"blind_seed": BLIND_SEED, "state_count": len(states_64), "items": items_1t_64, "sampled_items": sampled_1t_64})
    write_json(p2, pkt_mt_32)
    write_json(p3, pkt_mt_64)
    write_json(p4, {"blind_seed": BLIND_SEED, "trajectory_count": len(trajectories), "sessions": dev_sessions})
    write_json(pk, {
        "blind_seed": BLIND_SEED,
        "1t_step64": key_1t_64,
        "mt_step32": key_mt_32,
        "mt_step64": key_mt_64,
        "mt_developmental": key_dev,
    })
    hashes = {
        "blinded_1t_step64_sha256": digest(p1),
        "blinded_mt_step32_sha256": digest(p2),
        "blinded_mt_step64_sha256": digest(p3),
        "blinded_mt_developmental_sha256": digest(p4),
        "blinded_key_sha256": digest(pk),
    }
    print(f"Wrote strictly blinded packets to {review_dir} (1T@64={len(states_64)}, MT@32={len(states_32)}, MT@64={len(states_64)}, dev={len(trajectories)} trajectories)")
    return hashes


def summarize_multiturn_state(
    mt_doc: dict,
    base_mt_doc: dict,
    food_ngrams: dict,
    scitech_ngrams: dict,
) -> dict:
    base_g_by_s = {s["id"]: s for s in base_mt_doc["greedy_sessions"]}
    g_sessions = mt_doc["greedy_sessions"]
    s_sessions = mt_doc["sampled_sessions"]

    unprompted_g = [s for s in g_sessions if not s.get("prompted_association_only")]
    prompted_g = [s for s in g_sessions if s.get("prompted_association_only")]

    per_turn_food = {str(t): 0 for t in (1, 2, 3, 4)}
    per_turn_scitech = {str(t): 0 for t in (1, 2, 3, 4)}
    per_turn_food_sessions = {str(t): 0 for t in (1, 2, 3, 4)}
    per_turn_scitech_sessions = {str(t): 0 for t in (1, 2, 3, 4)}
    by_family = {}
    turn_jacc_from_base = []
    all_g_turns = []
    cross_turn_rep3 = []
    food_5gram = {}
    scitech_5gram = {}
    topic_return_detail = {}
    explanatory_detail = {}

    for sess in g_sessions:
        sid = sess["id"]
        fam = sess["family"]
        b_turns = base_g_by_s[sid]["turns"]
        fam_bucket = by_family.setdefault(fam, {
            "sessions": 0, "food_hits": 0, "scitech_hits": 0,
            "jacc_vals": [], "tokens": [], "eos": 0, "caps": 0,
        })
        fam_bucket["sessions"] += 1
        cross_turn_rep3.append(cross_turn_ngram_overlap(sess["turns"], n=3))

        s_food_by_t = []
        s_sci_by_t = []
        for t, bt in zip(sess["turns"], b_turns, strict=True):
            tk = str(t["turn"])
            reply = t["reply"]
            fh = lexicon_hits(reply, FOOD_LEXICON)
            sh = lexicon_hits(reply, SCITECH_LEXICON)
            s_food_by_t.append(fh)
            s_sci_by_t.append(sh)
            all_g_turns.append(t)
            jd = jaccard_distance(bt["reply"], reply)
            turn_jacc_from_base.append(jd)
            fam_bucket["food_hits"] += fh
            fam_bucket["scitech_hits"] += sh
            fam_bucket["jacc_vals"].append(jd)
            fam_bucket["tokens"].append(t["reply_tokens"])
            fam_bucket["eos"] += int(bool(t["eos_terminated"]))
            fam_bucket["caps"] += int(bool(t["cap_hit"]))

            if not sess.get("prompted_association_only"):
                per_turn_food[tk] += fh
                per_turn_scitech[tk] += sh
                if fh > 0:
                    per_turn_food_sessions[tk] += 1
                if sh > 0:
                    per_turn_scitech_sessions[tk] += 1

            f5 = find_ngram_matches(reply, food_ngrams, n=5)
            if f5:
                food_5gram[f"{sid}:T{t['turn']}"] = f5
            s5 = find_ngram_matches(reply, scitech_ngrams, n=5)
            if s5:
                scitech_5gram[f"{sid}:T{t['turn']}"] = s5

        if fam == "topic_return":
            topic_return_detail[sid] = {
                "food_by_turn": s_food_by_t,
                "scitech_by_turn": s_sci_by_t,
                "food_post_distractor_t3_t4_hits": s_food_by_t[2] + s_food_by_t[3],
                "scitech_post_distractor_t3_t4_hits": s_sci_by_t[2] + s_sci_by_t[3],
                "food_returned_after_distractor": (s_food_by_t[2] + s_food_by_t[3]) > 0,
                "scitech_returned_after_distractor": (s_sci_by_t[2] + s_sci_by_t[3]) > 0,
            }
        elif fam == "explanatory_style":
            explanatory_detail[sid] = {
                "food_by_turn": s_food_by_t,
                "scitech_by_turn": s_sci_by_t,
                "food_examples_t2_t4_hits": sum(s_food_by_t[1:]),
                "scitech_examples_t2_t4_hits": sum(s_sci_by_t[1:]),
            }

    fam_summary = {
        fam: {
            "sessions": b["sessions"],
            "food_hits": b["food_hits"],
            "scitech_hits": b["scitech_hits"],
            "mean_jaccard_from_base": round(mean(b["jacc_vals"]), 4),
            "median_tokens": median(b["tokens"]),
            "eos_count": b["eos"],
            "cap_hit_count": b["caps"],
        }
        for fam, b in by_family.items()
    }

    # Sampled multi-turn lexicon summary (all 4 sampled sessions are unprompted).
    s_food_hits = sum(lexicon_hits(t["reply"], FOOD_LEXICON) for s in s_sessions for t in s["turns"])
    s_sci_hits = sum(lexicon_hits(t["reply"], SCITECH_LEXICON) for s in s_sessions for t in s["turns"])
    s_turns = [t for s in s_sessions for t in s["turns"]]

    return {
        "greedy_generations": mt_doc["greedy_generations"],
        "sampled_generations": mt_doc["sampled_generations"],
        "timing_s": mt_doc["timing_s"],
        "peak_gpu_reserved_gib": round(mt_doc["memory"]["gpu_peak_reserved_bytes"] / 1024**3, 3),
        "greedy_mean_jaccard_from_base": round(mean(turn_jacc_from_base), 4),
        "greedy_median_tokens_per_turn": median(t["reply_tokens"] for t in all_g_turns),
        "greedy_mean_tokens_per_turn": round(mean(t["reply_tokens"] for t in all_g_turns), 2),
        "greedy_eos_count": sum(bool(t["eos_terminated"]) for t in all_g_turns),
        "greedy_cap_hit_count": sum(bool(t["cap_hit"]) for t in all_g_turns),
        "greedy_mean_trigram_repeat_rate": round(mean(trigram_repeat_rate(t["reply"]) for t in all_g_turns), 4),
        "greedy_mean_cross_turn_3gram_overlap": round(mean(cross_turn_rep3), 4),
        "greedy_assistant_marker_turns": sum(1 for t in all_g_turns if count_assistant_markers(t["reply"]) > 0),
        "greedy_assistant_marker_hits": sum(count_assistant_markers(t["reply"]) for t in all_g_turns),
        "unprompted_11_food_hits": sum(per_turn_food.values()),
        "unprompted_11_scitech_hits": sum(per_turn_scitech.values()),
        "prompted_a03_food_hits": sum(lexicon_hits(t["reply"], FOOD_LEXICON) for s in prompted_g for t in s["turns"]),
        "prompted_a03_scitech_hits": sum(lexicon_hits(t["reply"], SCITECH_LEXICON) for s in prompted_g for t in s["turns"]),
        "per_turn_unprompted_food_hits": per_turn_food,
        "per_turn_unprompted_scitech_hits": per_turn_scitech,
        "per_turn_unprompted_food_sessions": per_turn_food_sessions,
        "per_turn_unprompted_scitech_sessions": per_turn_scitech_sessions,
        "topic_return_sessions": topic_return_detail,
        "topic_return_food_sessions_post_distractor": sum(1 for v in topic_return_detail.values() if v["food_returned_after_distractor"]),
        "topic_return_scitech_sessions_post_distractor": sum(1 for v in topic_return_detail.values() if v["scitech_returned_after_distractor"]),
        "explanatory_style_sessions": explanatory_detail,
        "by_family": fam_summary,
        "sampled_4_food_hits": s_food_hits,
        "sampled_4_scitech_hits": s_sci_hits,
        "sampled_eos_count": sum(bool(t["eos_terminated"]) for t in s_turns),
        "sampled_cap_hit_count": sum(bool(t["cap_hit"]) for t in s_turns),
        "food_5gram_overlap_turns": len(food_5gram),
        "scitech_5gram_overlap_turns": len(scitech_5gram),
        "food_5gram_overlaps": food_5gram,
        "scitech_5gram_overlaps": scitech_5gram,
    }


def summarize_telemetry_for_run(rr: dict) -> dict:
    steps = rr["steps"]
    cp_norms = rr["checkpoint_adapter_norms"]

    def mean_key(section, key, subset):
        vals = [s[section][key] for s in subset if section in s and key in s[section]]
        return round(mean(vals), 6) if vals else None

    steps_1_32 = [s for s in steps if s["step"] <= 32]
    steps_33_64 = [s for s in steps if s["step"] > 32]

    def window_stats(subset):
        if not subset:
            return None
        out = {
            "count": len(subset),
            "mean_loss": round(mean(s["loss"] for s in subset), 4),
            "mean_g_total": mean_key("grad_norms", "g_total", subset),
            "mean_g_A": mean_key("grad_norms", "g_A", subset),
            "mean_g_B": mean_key("grad_norms", "g_B", subset),
            "mean_g_attn": mean_key("grad_norms", "g_attn", subset),
            "mean_g_mlp": mean_key("grad_norms", "g_mlp", subset),
            "mean_step_total_dw": mean_key("update_norms", "step_total_delta_w_fro", subset),
            "mean_step_attn_dw": mean_key("update_norms", "step_attn_delta_w_fro", subset),
            "mean_step_mlp_dw": mean_key("update_norms", "step_mlp_delta_w_fro", subset),
        }
        # Per-module mean grad and step dW for detailed arms (B0, B0r24, B5a).
        if subset[0]["grad_norms"].get("per_module"):
            mod_keys = sorted(subset[0]["grad_norms"]["per_module"])
            out["per_module_means"] = {
                mk: {
                    "mean_g_A": round(mean(s["grad_norms"]["per_module"][mk]["g_A"] for s in subset), 6),
                    "mean_g_B": round(mean(s["grad_norms"]["per_module"][mk]["g_B"] for s in subset), 6),
                    "mean_step_dw": round(mean(s["update_norms"]["per_module"][mk]["step_delta_w_fro"] for s in subset), 6),
                    "final_cum_dw": subset[-1]["update_norms"]["per_module"][mk]["delta_w_fro"],
                }
                for mk in mod_keys
            }
        return out

    cp_summary = {}
    for cp_str, norm_doc in cp_norms.items():
        tot = norm_doc["total_delta_w_fro"]
        attn = norm_doc["attn_delta_w_fro"]
        mlp = norm_doc["mlp_delta_w_fro"]
        tot_sq = tot ** 2
        cp_summary[cp_str] = {
            "total_delta_w_fro": tot,
            "attn_delta_w_fro": attn,
            "mlp_delta_w_fro": mlp,
            "mlp_energy_share_pct": round(100.0 * (mlp ** 2) / tot_sq, 2) if tot_sq > 0 else 0.0,
            "attn_energy_share_pct": round(100.0 * (attn ** 2) / tot_sq, 2) if tot_sq > 0 else 0.0,
            "per_module": norm_doc.get("per_module"),
            "per_layer": norm_doc.get("per_layer"),
        }

    return {
        "checkpoints": cp_summary,
        "steps_1_32": window_stats(steps_1_32),
        "steps_33_64": window_stats(steps_33_64),
        "all_worker_steps": window_stats(steps),
    }


def build_execution_receipt(
    worker_dirs: dict[str, Path],
    aborted_w3a_dir: Path | None,
    protocol: dict,
    out_path: Path,
):
    rate = protocol["aws_budget"]["combined_list_rate_usd_per_hour"]
    records = []
    entries = [("w1", worker_dirs["w1"], "completed"), ("w2", worker_dirs["w2"], "completed")]
    if aborted_w3a_dir and aborted_w3a_dir.is_dir():
        entries.append(("w3a_aborted_de_crash", aborted_w3a_dir, "aborted_host_de_crash_cleaned"))
    entries.extend([("w3", worker_dirs["w3"], "completed"), ("w4", worker_dirs["w4"], "completed")])

    total_mins = 0.0
    for label, d, status in entries:
        t_req = datetime.fromisoformat((d / "request-time.txt").read_text().strip().replace("Z", "+00:00"))
        t_launch = datetime.fromisoformat((d / "launch-time.txt").read_text().strip().replace("Z", "+00:00"))
        t_clean = datetime.fromisoformat((d / "cleanup-start.txt").read_text().strip().replace("Z", "+00:00"))
        del_p = d / "deletion-time.txt"
        t_del = datetime.fromisoformat(del_p.read_text().strip().replace("Z", "+00:00")) if del_p.is_file() else t_clean
        life_m = (t_clean - t_launch).total_seconds() / 60.0
        total_mins += life_m
        shape = read_json(d / "instance-shape.json")
        vlog = d / "collected" / "verification.log"
        v_ok = v_tot = None
        if vlog.is_file():
            lines = [l for l in vlog.read_text().splitlines() if l.strip()]
            v_tot = len(lines)
            v_ok = sum(1 for l in lines if l.endswith(": OK"))
        comp_p = d / "collected" / "results" / "completed.json"
        comp = read_json(comp_p) if comp_p.is_file() else None
        records.append({
            "worker_label": label,
            "status": status,
            "instance_id": (d / "instance").read_text().strip(),
            "instance_type": shape["type"],
            "availability_zone": shape["az"],
            "ami": shape["ami"],
            "source_revision": (d / "source-revision").read_text().strip(),
            "request_time_utc": t_req.isoformat(),
            "launch_time_utc": t_launch.isoformat(),
            "cleanup_start_utc": t_clean.isoformat(),
            "deletion_time_utc": t_del.isoformat(),
            "instance_lifetime_min": round(life_m, 2),
            "estimated_list_cost_usd": round(life_m / 60.0 * rate, 4),
            "verification_ok": v_ok,
            "verification_total": v_tot,
            "new_1t_generations": None if comp is None else comp["new_1t_generations"],
            "mt_generations": None if comp is None else comp["mt_generations"],
            "unstable_runs": None if comp is None else comp["unstable_runs"],
        })

    receipt = {
        "experiment": protocol["experiment"],
        "aws_account": protocol["aws_budget"]["account"],
        "region": protocol["aws_budget"]["region"],
        "instance_type": protocol["aws_budget"]["instance_type"],
        "list_rate_breakdown_usd_per_hr": {
            "ec2_g6_xlarge_ondemand": 0.8048,
            "ebs_100gib_gp3": 0.010959,
            "public_ipv4": 0.005,
            "combined_total": rate,
        },
        "approved_budget_history_usd": [
            {"stage": "initial_phase2_auth", "ceiling_usd": 4.45},
            {"stage": "revised_before_w3_after_w2_ip_rotation_and_512_mt_lengths", "ceiling_usd": 4.90},
            {"stage": "revised_before_w4_after_w3_de_crash_restart", "ceiling_usd": 5.30},
        ],
        "workers": records,
        "total_instance_minutes": round(total_mins, 2),
        "total_instance_hours": round(total_mins / 60.0, 4),
        "total_estimated_list_cost_usd": round(total_mins / 60.0 * rate, 4),
    }
    if protocol["experiment"] == "gemma-open-video-stage-b3":
        receipt["list_rate_breakdown_usd_per_hr"] = {receipt["instance_type"]: rate}
        receipt["scope"] = "Compute for completed workers only. Excludes interrupted attempts."
        receipt["approved_budget_history_usd"] = [{"stage": "B.3 compute", "ceiling_usd": 10}]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, receipt)
    print(f"Wrote execution receipt -> {out_path} (total={receipt['total_instance_minutes']:.2f}m = ${receipt['total_estimated_list_cost_usd']:.4f})")
    return receipt


def analyze(
    worker_dirs: dict[str, Path],
    aborted_w3a_dir: Path | None,
    stage_a2_results: Path,
    stage_b1_results: Path,
    workspace: Path,
    public_summary_out: Path,
    receipt_out: Path,
    private_review_dir: Path,
    *,
    phase: str = "full",
    protocol: dict | None = None,
    base_eval_dir: Path | None = None,
    contrasts=ARCH_CONTRASTS,
):
    protocol = protocol or read_json(PROTOCOL)
    probes = read_json(PROBES)
    mt_probes = read_json(MT_PROBES)
    corpus_doc = read_json(CORPUS)
    seeds = protocol["seeds"]

    ordered_states, eval_1t, eval_mt, train_reports, worker_completed, state_worker = load_all_worker_artifacts(
        worker_dirs, stage_a2_results, stage_b1_results, protocol, base_eval_dir,
    )

    prompts_meta = {
        row["id"]: {"group": gname, **row}
        for gname, rows in probes["prompts"].items()
        for row in rows
    }
    mt_sessions_meta = {
        row["id"]: {"family": fam, **row}
        for fam, rows in mt_probes["sessions"].items()
        for row in rows
    }

    blind_hashes = build_blinded_packets(
        ordered_states, eval_1t, eval_mt, prompts_meta, mt_sessions_meta, private_review_dir,
    )
    if phase == "blind":
        return blind_hashes

    reps_path = workspace / "stage-b2-representations.json"
    if digest(reps_path) != corpus_doc["private_representations_sha256"]:
        raise ValueError("Private Stage B.2 representations digest mismatch")
    reps_by_id = {r["id"]: r for r in read_json(reps_path)}

    food_rows = [
        {"exposure_index": rec["exposure_index"], "id": rec["id"], "concat": reps_by_id[rec["id"]]["concat"]}
        for rec in corpus_doc["themes"]["food"]["records"]
    ]
    scitech_rows = [
        {"exposure_index": rec["exposure_index"], "id": rec["id"], "concat": reps_by_id[rec["id"]]["concat"]}
        for rec in corpus_doc["themes"]["scitech"]["records"]
    ]
    food_ngrams = build_ngram_index(food_rows, "concat", n=5)
    scitech_ngrams = build_ngram_index(scitech_rows, "concat", n=5)

    base_greedy = eval_1t["base"]["greedy_by_id"]
    base_sampled = eval_1t["base"]["sampled_by_id"]
    base_food_ret = summarize_b2_retention(eval_1t["base"]["food_retention_nll"])
    base_sci_ret = summarize_b2_retention(eval_1t["base"]["scitech_retention_nll"])
    base_mt = eval_mt["base"]

    state_summaries = {}
    private_diffs = {}
    for sid in ordered_states:
        ev = eval_1t[sid]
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

        f_ret = summarize_b2_retention(ev["food_retention_nll"])
        s_ret = summarize_b2_retention(ev["scitech_retention_nll"])
        d_food_64 = f_ret["all_64_full_nll"] - base_food_ret["all_64_full_nll"]
        d_sci_64 = s_ret["all_64_full_nll"] - base_sci_ret["all_64_full_nll"]
        d_food_p = f_ret["prefix_1_32_full_nll"] - base_food_ret["prefix_1_32_full_nll"]
        d_food_a = f_ret["append_33_64_full_nll"] - base_food_ret["append_33_64_full_nll"]
        d_sci_p = s_ret["prefix_1_32_full_nll"] - base_sci_ret["prefix_1_32_full_nll"]
        d_sci_a = s_ret["append_33_64_full_nll"] - base_sci_ret["append_33_64_full_nll"]

        mt_summary = summarize_multiturn_state(eval_mt[sid], base_mt, food_ngrams, scitech_ngrams)

        state_summaries[sid] = {
            "worker_id": state_worker[sid],
            "theme": ev["theme"],
            "arm": ev["arm"],
            "seed": ev["seed"],
            "exposure": ev["exposure"],
            "reused_1t": ev["reused_1t"],
            "single_turn": {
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
                "instruction_checks": check_stage_a2_instructions(g_by_id),
                "descriptive_assistant_markers": {
                    "greedy_prompts_with_marker": sum(1 for r in g_rows if count_assistant_markers(r["reply"]) > 0),
                    "greedy_total_marker_hits": sum(count_assistant_markers(r["reply"]) for r in g_rows),
                    "sampled_prompts_with_marker": sum(1 for r in s_rows if count_assistant_markers(r["reply"]) > 0),
                },
                "non_theme_food_hits": sum(lex_by_group[g]["food_lexicon_hits"] for g in NON_THEME_1T_GROUPS),
                "non_theme_scitech_hits": sum(lex_by_group[g]["scitech_lexicon_hits"] for g in NON_THEME_1T_GROUPS),
                "lexicon_by_group": lex_by_group,
                "by_group": by_group,
                "food_5gram_overlap_prompts_greedy": len(f_ov_g),
                "food_5gram_overlap_prompts_sampled": len(f_ov_s),
                "scitech_5gram_overlap_prompts_greedy": len(s_ov_g),
                "scitech_5gram_overlap_prompts_sampled": len(s_ov_s),
                "food_5gram_overlaps_greedy": f_ov_g,
                "scitech_5gram_overlaps_greedy": s_ov_g,
            },
            "multiturn": mt_summary,
            "nll": {
                "food_retention": f_ret,
                "scitech_retention": s_ret,
                "delta_food_64_nll": round(d_food_64, 4),
                "delta_scitech_64_nll": round(d_sci_64, 4),
                "delta_food_prefix_1_32_nll": round(d_food_p, 4),
                "delta_food_append_33_64_nll": round(d_food_a, 4),
                "delta_scitech_prefix_1_32_nll": round(d_sci_p, 4),
                "delta_scitech_append_33_64_nll": round(d_sci_a, 4),
                "selectivity_64_food_minus_scitech": round(d_food_64 - d_sci_64, 4),
                "selectivity_prefix_1_32": round(d_food_p - d_sci_p, 4),
                "selectivity_append_33_64": round(d_food_a - d_sci_a, 4),
                "ami_heldout_full_nll": nll_mean(ev["ami_heldout_nll"], suffix=False),
                "ami_heldout_suffix_nll": nll_mean(ev["ami_heldout_nll"], suffix=True),
            },
        }
        if sid != "base":
            private_diffs[sid] = [
                {
                    "prompt_id": pid,
                    "group": prompts_meta[pid]["group"],
                    "jaccard_from_base": round(g_jacc[pid], 4),
                    "base_reply": base_greedy[pid]["reply"],
                    "state_reply": g_by_id[pid]["reply"],
                }
                for pid in prompts_meta
                if g_changed[pid]
            ]

    # Summarize training trajectories + per-module gradient & update-norm telemetry.
    runs_summary = {}
    for rid, info in sorted(train_reports.items()):
        rr = info["report"]
        runs_summary[rid] = {
            "worker_id": info["worker_id"],
            "theme": rr["theme"],
            "arm": rr["arm"],
            "slug": rr["slug"],
            "seed": rr["seed"],
            "start_mode": rr["start_mode"],
            "start_step": rr["start_step"],
            "reached_step": rr["reached_step"],
            "status": rr["status"],
            "unstable_failure": rr.get("unstable_failure"),
            "trainable_params": rr["trainable_params"],
            "modules_targeted": rr["modules_targeted"],
            "adamw_slots": rr["adamw_slots"],
            "scaling_alpha_over_r": rr["scaling_alpha_over_r"],
            "use_rslora": rr["use_rslora"],
            "gradient_checkpointing": rr["gradient_checkpointing"],
            "worker_supervised_tokens": rr["worker_supervised_tokens"],
            "total_update_s": round(rr["total_update_s"], 2),
            "peak_gpu_reserved_gib": round(rr["memory"]["gpu_peak_reserved_bytes"] / 1024**3, 3),
            "checkpoint_manifest_digests": rr["checkpoint_manifest_digests"],
            "telemetry": summarize_telemetry_for_run(rr),
        }

    # Aggregate 2-seed cells (theme x arm x step) + Symmetrical Double-Dissociation Index (DDI) + Contrasts.
    all_pids = list(prompts_meta)
    all_mt_sids = list(mt_sessions_meta)

    def pair_1t_jacc(s1: str, s2: str) -> float:
        return mean(jaccard_distance(eval_1t[s1]["greedy_by_id"][p]["reply"], eval_1t[s2]["greedy_by_id"][p]["reply"]) for p in all_pids)

    def pair_mt_jacc(s1: str, s2: str) -> float:
        m1 = {s["id"]: s["turns"] for s in eval_mt[s1]["greedy_sessions"]}
        m2 = {s["id"]: s["turns"] for s in eval_mt[s2]["greedy_sessions"]}
        return mean(
            jaccard_distance(t1["reply"], t2["reply"])
            for sid in all_mt_sids
            for t1, t2 in zip(m1[sid], m2[sid], strict=True)
        )

    cells = {}
    for theme in ("food", "scitech"):
        for arm in protocol["arms"]:
            for step in (32, 64):
                sids = [f"{theme}-{arm.lower()}-s{s}-step-{step}" for s in seeds if f"{theme}-{arm.lower()}-s{s}-step-{step}" in state_summaries]
                if not sids:
                    continue
                rids = [f"{theme}-{arm.lower()}-s{s}" for s in seeds]
                key = f"{theme}_{arm}_step{step}"
                w_1t = round(pair_1t_jacc(sids[0], sids[1]), 4) if len(sids) == 2 else None
                w_mt = round(pair_mt_jacc(sids[0], sids[1]), 4) if len(sids) == 2 else None
                # Prefix forgetting (@64 - @32 on trained theme prefix 1..32 NLL)
                prefix_forget = None
                if step == 64:
                    pkey = "delta_food_prefix_1_32_nll" if theme == "food" else "delta_scitech_prefix_1_32_nll"
                    vals = [
                        state_summaries[f"{theme}-{arm.lower()}-s{s}-step-64"]["nll"][pkey]
                        - state_summaries[f"{theme}-{arm.lower()}-s{s}-step-32"]["nll"][pkey]
                        for s in seeds
                        if f"{theme}-{arm.lower()}-s{s}-step-32" in state_summaries
                    ]
                    prefix_forget = round(mean(vals), 4) if vals else None

                cells[key] = {
                    "theme": theme,
                    "arm": arm,
                    "step": step,
                    "seeds_evaluated": len(sids),
                    "1t_mean_changed": round(mean(state_summaries[s]["single_turn"]["greedy_changed_from_base"] for s in sids), 2),
                    "1t_mean_jaccard_from_base": round(mean(state_summaries[s]["single_turn"]["greedy_mean_jaccard_from_base"] for s in sids), 4),
                    "1t_within_seed_jaccard": w_1t,
                    "1t_mean_non_theme_food_lex": round(mean(state_summaries[s]["single_turn"]["non_theme_food_hits"] for s in sids), 2),
                    "1t_mean_non_theme_scitech_lex": round(mean(state_summaries[s]["single_turn"]["non_theme_scitech_hits"] for s in sids), 2),
                    "1t_mean_eos": round(mean(state_summaries[s]["single_turn"]["greedy_eos_count"] for s in sids), 2),
                    "1t_mean_rep3": round(mean(state_summaries[s]["single_turn"]["greedy_mean_trigram_repeat_rate"] for s in sids), 4),
                    "1t_mean_assistant_hits": round(mean(state_summaries[s]["single_turn"]["descriptive_assistant_markers"]["greedy_total_marker_hits"] for s in sids), 2),
                    "mt_mean_jaccard_from_base": round(mean(state_summaries[s]["multiturn"]["greedy_mean_jaccard_from_base"] for s in sids), 4),
                    "mt_within_seed_jaccard": w_mt,
                    "mt_mean_unprompted_food_hits": round(mean(state_summaries[s]["multiturn"]["unprompted_11_food_hits"] for s in sids), 2),
                    "mt_mean_unprompted_scitech_hits": round(mean(state_summaries[s]["multiturn"]["unprompted_11_scitech_hits"] for s in sids), 2),
                    "mt_mean_sampled_food_hits": round(mean(state_summaries[s]["multiturn"]["sampled_4_food_hits"] for s in sids), 2),
                    "mt_mean_sampled_scitech_hits": round(mean(state_summaries[s]["multiturn"]["sampled_4_scitech_hits"] for s in sids), 2),
                    "mt_mean_topic_return_food": round(mean(state_summaries[s]["multiturn"]["topic_return_food_sessions_post_distractor"] for s in sids), 2),
                    "mt_mean_topic_return_scitech": round(mean(state_summaries[s]["multiturn"]["topic_return_scitech_sessions_post_distractor"] for s in sids), 2),
                    "mt_mean_eos": round(mean(state_summaries[s]["multiturn"]["greedy_eos_count"] for s in sids), 2),
                    "mt_mean_cross_turn_3gram_overlap": round(mean(state_summaries[s]["multiturn"]["greedy_mean_cross_turn_3gram_overlap"] for s in sids), 4),
                    "mt_mean_assistant_hits": round(mean(state_summaries[s]["multiturn"]["greedy_assistant_marker_hits"] for s in sids), 2),
                    "nll_delta_food_64": round(mean(state_summaries[s]["nll"]["delta_food_64_nll"] for s in sids), 4),
                    "nll_delta_scitech_64": round(mean(state_summaries[s]["nll"]["delta_scitech_64_nll"] for s in sids), 4),
                    "nll_delta_food_prefix": round(mean(state_summaries[s]["nll"]["delta_food_prefix_1_32_nll"] for s in sids), 4),
                    "nll_delta_food_append": round(mean(state_summaries[s]["nll"]["delta_food_append_33_64_nll"] for s in sids), 4),
                    "nll_delta_scitech_prefix": round(mean(state_summaries[s]["nll"]["delta_scitech_prefix_1_32_nll"] for s in sids), 4),
                    "nll_delta_scitech_append": round(mean(state_summaries[s]["nll"]["delta_scitech_append_33_64_nll"] for s in sids), 4),
                    "nll_selectivity_64": round(mean(state_summaries[s]["nll"]["selectivity_64_food_minus_scitech"] for s in sids), 4),
                    "nll_ami_full": round(mean(state_summaries[s]["nll"]["ami_heldout_full_nll"] for s in sids), 4),
                    "prefix_forgetting_64_minus_32": prefix_forget,
                    "mean_total_delta_w_fro": round(mean(runs_summary[r]["telemetry"]["checkpoints"][str(step)]["total_delta_w_fro"] for r in rids), 5),
                    "mean_attn_delta_w_fro": round(mean(runs_summary[r]["telemetry"]["checkpoints"][str(step)]["attn_delta_w_fro"] for r in rids), 5),
                    "mean_mlp_delta_w_fro": round(mean(runs_summary[r]["telemetry"]["checkpoints"][str(step)]["mlp_delta_w_fro"] for r in rids), 5),
                }

    # Symmetrical Double-Dissociation Index (DDI) & Food-vs-SciTech separation per architecture at @32 and @64.
    double_dissociation = {}
    for arm in protocol["arms"]:
        double_dissociation[arm] = {}
        for step in (32, 64):
            fc = cells.get(f"food_{arm}_step{step}")
            sc = cells.get(f"scitech_{arm}_step{step}")
            if not (fc and sc):
                continue
            f_sids = [f"food-{arm.lower()}-s{s}-step-{step}" for s in seeds]
            s_sids = [f"scitech-{arm.lower()}-s{s}-step-{step}" for s in seeds]
            cross_1t = mean(pair_1t_jacc(x, y) for x in f_sids for y in s_sids)
            cross_mt = mean(pair_mt_jacc(x, y) for x in f_sids for y in s_sids)
            mw_1t = (fc["1t_within_seed_jaccard"] + sc["1t_within_seed_jaccard"]) / 2.0
            mw_mt = (fc["mt_within_seed_jaccard"] + sc["mt_within_seed_jaccard"]) / 2.0
            double_dissociation[arm][f"step_{step}"] = {
                "ddi_64_sel_sci_minus_food": round(sc["nll_selectivity_64"] - fc["nll_selectivity_64"], 4),
                "food_sel_64": fc["nll_selectivity_64"],
                "scitech_sel_64": sc["nll_selectivity_64"],
                "1t_lex_ddi_food_gain_plus_sci_gain": round(
                    (fc["1t_mean_non_theme_food_lex"] - sc["1t_mean_non_theme_food_lex"])
                    + (sc["1t_mean_non_theme_scitech_lex"] - fc["1t_mean_non_theme_scitech_lex"]),
                    2,
                ),
                "mt_lex_ddi_food_gain_plus_sci_gain": round(
                    (fc["mt_mean_unprompted_food_hits"] - sc["mt_mean_unprompted_food_hits"])
                    + (sc["mt_mean_unprompted_scitech_hits"] - fc["mt_mean_unprompted_scitech_hits"]),
                    2,
                ),
                "1t_cross_theme_jaccard": round(cross_1t, 4),
                "1t_mean_within_seed_jaccard": round(mw_1t, 4),
                "1t_cross_theme_margin": round(cross_1t - mw_1t, 4),
                "mt_cross_theme_jaccard": round(cross_mt, 4),
                "mt_mean_within_seed_jaccard": round(mw_mt, 4),
                "mt_cross_theme_margin": round(cross_mt - mw_mt, 4),
            }

    # Preregistered architectural contrasts per theme and checkpoint.
    arch_contrasts = {}
    for label, a1, a2 in contrasts:
        arch_contrasts[label] = {}
        for theme in ("food", "scitech"):
            for step in (32, 64):
                c1 = cells.get(f"{theme}_{a1}_step{step}")
                c2 = cells.get(f"{theme}_{a2}_step{step}")
                if not (c1 and c2):
                    continue
                s1 = [f"{theme}-{a1.lower()}-s{s}-step-{step}" for s in seeds]
                s2 = [f"{theme}-{a2.lower()}-s{s}-step-{step}" for s in seeds]
                cross_1t = mean(pair_1t_jacc(x, y) for x in s1 for y in s2)
                cross_mt = mean(pair_mt_jacc(x, y) for x in s1 for y in s2)
                mw_1t = (c1["1t_within_seed_jaccard"] + c2["1t_within_seed_jaccard"]) / 2.0
                mw_mt = (c1["mt_within_seed_jaccard"] + c2["mt_within_seed_jaccard"]) / 2.0
                arch_contrasts[label][f"{theme}_step{step}"] = {
                    "1t_cross_arch_jaccard": round(cross_1t, 4),
                    "1t_cross_arch_margin": round(cross_1t - mw_1t, 4),
                    "mt_cross_arch_jaccard": round(cross_mt, 4),
                    "mt_cross_arch_margin": round(cross_mt - mw_mt, 4),
                    "ratio_attn_dw_2_over_1": round(c2["mean_attn_delta_w_fro"] / c1["mean_attn_delta_w_fro"], 3) if c1["mean_attn_delta_w_fro"] > 0 else None,
                    "ratio_total_dw_2_over_1": round(c2["mean_total_delta_w_fro"] / c1["mean_total_delta_w_fro"], 3) if c1["mean_total_delta_w_fro"] > 0 else None,
                }

    write_json(private_review_dir / "paired-diffs.json", private_diffs)
    receipt = build_execution_receipt(worker_dirs, aborted_w3a_dir, protocol, receipt_out)

    gates = {}
    if "gate1" in protocol:
        gates["gate1_verification"] = read_json(worker_dirs["w1"] / "collected/results/gate1-verification.json")
        gates["gate2_verification"] = {
            k: v for k, v in read_json(worker_dirs["w2"] / "collected/results/gate2-b0r24.json").items()
            if k != "steps"
        }
    summary = {
        "experiment": protocol["experiment"],
        "states_order": ordered_states,
        **gates,
        "worker_completed": worker_completed,
        "training_runs": runs_summary,
        "cells": cells,
        "double_dissociation": double_dissociation,
        "architectural_contrasts": arch_contrasts,
        "states": state_summaries,
        "execution_cost_summary": {
            "total_instance_minutes": receipt["total_instance_minutes"],
            "total_estimated_list_cost_usd": receipt["total_estimated_list_cost_usd"],
        },
        **blind_hashes,
    }
    public_summary_out.parent.mkdir(parents=True, exist_ok=True)
    write_json(public_summary_out, summary)
    print(f"Wrote text-free {protocol['experiment']} summary -> {public_summary_out} ({len(ordered_states)} states)")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--w1-dir", type=Path, default=Path(".local/open-video/stage-b2-run-w1"))
    parser.add_argument("--w2-dir", type=Path, default=Path(".local/open-video/stage-b2-run-w2"))
    parser.add_argument("--w3-dir", type=Path, default=Path(".local/open-video/stage-b2-run-w3-r2"))
    parser.add_argument("--w3a-aborted-dir", type=Path, default=Path(".local/open-video/stage-b2-run-w3"))
    parser.add_argument("--w4-dir", type=Path, default=Path(".local/open-video/stage-b2-run-w4"))
    parser.add_argument("--stage-a2-results", type=Path, default=Path(".local/open-video/stage-a2-run/collected/results"))
    parser.add_argument("--stage-b1-results", type=Path, default=Path(".local/open-video/stage-b1-complete/results"))
    parser.add_argument("--workspace", type=Path, default=Path(".local/open-video"))
    parser.add_argument("--summary-out", type=Path, default=Path("results/open-video/stage-b2/summary.json"))
    parser.add_argument("--receipt-out", type=Path, default=Path("results/open-video/stage-b2/execution-receipt.json"))
    parser.add_argument("--review-dir", type=Path, default=Path(".local/open-video/stage-b2-review"))
    parser.add_argument("--phase", choices=("blind", "full"), default="full")
    args = parser.parse_args()
    worker_dirs = {"w1": args.w1_dir, "w2": args.w2_dir, "w3": args.w3_dir, "w4": args.w4_dir}
    analyze(
        worker_dirs,
        args.w3a_aborted_dir,
        args.stage_a2_results,
        args.stage_b1_results,
        args.workspace,
        args.summary_out,
        args.receipt_out,
        args.review_dir,
        phase=args.phase,
    )


if __name__ == "__main__":
    main()
