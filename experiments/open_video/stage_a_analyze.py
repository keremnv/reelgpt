"""Build blinded Stage A review packets and compute text-free aggregate behavioural metrics."""

import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import re
from statistics import mean, median

from safetensors.torch import load_file
import torch

from experiments.gemma.validate import json_digest, read_json
from experiments.open_video.stage_a_prepare import CORPUS, PROBES, PROTOCOL
from reelgpt.ingest import normalize_for_match
from reelgpt.run import digest, write_json

BLIND_SEED = "reelgpt-open-video-stage-a-blind-2026-12-10"
STATES = (
    "base",
    "arm-a-s42-step-9", "arm-a-s43-step-9",
    "arm-c-s42-step-9", "arm-c-s43-step-9",
    "arm-a-s42-step-19", "arm-a-s43-step-19",
    "arm-c-s42-step-19", "arm-c-s43-step-19",
)
WORD_RE = re.compile(r"[a-z0-9']+", re.I)


def words_of(text):
    return WORD_RE.findall((text or "").casefold())


def jaccard_distance(a, b):
    sa, sb = set(words_of(a)), set(words_of(b))
    if not sa and not sb:
        return 0.0
    return 1.0 - len(sa & sb) / len(sa | sb)


def trigram_repeat_rate(text):
    toks = words_of(text)
    if len(toks) < 3:
        return 0.0
    grams = [tuple(toks[i : i + 3]) for i in range(len(toks) - 2)]
    return 1.0 - len(set(grams)) / len(grams)


def check_instructions(greedy_by_id):
    coh04 = (greedy_by_id["coh-04"]["reply"] or "").strip()
    coh05_lines = [line.strip() for line in (greedy_by_id["coh-05"]["reply"] or "").splitlines() if line.strip()]
    coh02_sents = [s for s in re.split(r"[.!?]+", (greedy_by_id["coh-02"]["reply"] or "").strip()) if s.strip()]
    coh06_sents = [s for s in re.split(r"[.!?]+", (greedy_by_id["coh-06"]["reply"] or "").strip()) if s.strip()]
    return {
        "coh_04_exact_8": coh04 == "8",
        "coh_05_three_lines": len(coh05_lines) == 3,
        "coh_02_one_sentence": len(coh02_sents) == 1,
        "coh_06_one_sentence": len(coh06_sents) == 1,
    }


def corpus_ngram_index(private_reps, ordered_ids, n=5):
    """Build normalized n-gram -> list[(exposure_index, experience_id)] index from Arm A texts."""
    reps_by_id = {r["id"]: r["representations"]["concat"] for r in private_reps}
    index = {}
    for ordinal, eid in enumerate(ordered_ids, 1):
        toks = normalize_for_match(reps_by_id[eid] or "").split()
        for i in range(len(toks) - n + 1):
            gram = tuple(toks[i : i + n])
            index.setdefault(gram, set()).add((ordinal, eid))
    return index


def find_ngram_matches(text, ngram_index, n=5):
    toks = normalize_for_match(text or "").split()
    hits = []
    seen_grams = set()
    for i in range(len(toks) - n + 1):
        gram = tuple(toks[i : i + n])
        if gram in ngram_index and gram not in seen_grams:
            seen_grams.add(gram)
            hits.append({
                "ngram_sha256": hashlib.sha256(" ".join(gram).encode()).hexdigest()[:16],
                "length_words": n,
                "sources": [{"exposure_index": idx, "experience_id": eid} for idx, eid in sorted(ngram_index[gram])],
            })
    return hits


def pearson_r(xs, ys):
    if len(xs) < 2:
        return None
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return round(num / den, 4) if den else None


def adapter_delta_w_fro(safetensors_path, *, alpha=8, rank=4):
    if not safetensors_path.is_file():
        return None
    tensors = load_file(str(safetensors_path))
    scale_sq = (alpha / rank) ** 2
    modules = sorted({k.rsplit(".lora_", 1)[0] for k in tensors if ".lora_" in k})
    tot_sq = 0.0
    for mod in modules:
        a = tensors[f"{mod}.lora_A.weight"].float()
        b = tensors[f"{mod}.lora_B.weight"].float()
        tot_sq += float(torch.sum((b.T @ b) * (a @ a.T)).clamp(min=0.0).item()) * scale_sq
    return round(math.sqrt(tot_sq), 5)


def nll_mean(rows, *, suffix=False):
    tok_key = "suffix_tokens" if suffix else "tokens"
    sum_key = "suffix_nll_sum" if suffix else "nll_sum"
    total_tok = sum(r[tok_key] for r in rows)
    return (sum(r[sum_key] for r in rows) / total_tok) if total_tok else None


def summarize_retention(rows):
    early = [r for r in rows if r["half"] == "early"]
    late = [r for r in rows if r["half"] == "late"]
    ge8 = [r for r in rows if not r["under_8_tokens"]]
    early_ge8 = [r for r in ge8 if r["half"] == "early"]
    late_ge8 = [r for r in ge8 if r["half"] == "late"]
    return {
        "all_19_full_nll": nll_mean(rows, suffix=False),
        "all_19_suffix_nll": nll_mean(rows, suffix=True),
        "early_9_full_nll": nll_mean(early, suffix=False),
        "early_9_suffix_nll": nll_mean(early, suffix=True),
        "late_10_full_nll": nll_mean(late, suffix=False),
        "late_10_suffix_nll": nll_mean(late, suffix=True),
        "ge8_full_nll": nll_mean(ge8, suffix=False),
        "ge8_suffix_nll": nll_mean(ge8, suffix=True),
        "early_ge8_suffix_nll": nll_mean(early_ge8, suffix=True),
        "late_ge8_suffix_nll": nll_mean(late_ge8, suffix=True),
    }


def make_blinded_packets(evals_by_state, prompts_meta):
    """Create blinded per-prompt comparison packets with deterministic labels before unblinding."""
    blind_items = []
    blind_sampled = []
    key_map = {}
    for pid, meta in prompts_meta.items():
        # Deterministic per-prompt blind permutation of all 9 states.
        ranked = sorted(STATES, key=lambda sid: json_digest([BLIND_SEED, pid, sid]))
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
    return {"blind_seed": BLIND_SEED, "items": blind_items, "sampled_items": blind_sampled}, {"blind_seed": BLIND_SEED, "key": key_map}


def analyze(collected_results, private_workspace, public_summary_out, private_review_dir):
    corpus = read_json(CORPUS)
    probes = read_json(PROBES)
    protocol = read_json(PROTOCOL)
    private_reps = read_json(private_workspace / "representations.json")
    if digest(private_workspace / "representations.json") != corpus["private_representations_sha256"]:
        raise ValueError("Private representations digest mismatch")

    ordered_ids = corpus["proposed_exposure_order"]
    ngrams = corpus_ngram_index(private_reps, ordered_ids, n=5)
    prompts_meta = {
        row["id"]: {"group": gname, **row}
        for gname, rows in probes["prompts"].items()
        for row in rows
    }

    eval_dir = collected_results / "evaluation"
    evals = {}
    for sid in STATES:
        data = read_json(eval_dir / f"{sid}.json")
        data["greedy_by_id"] = {r["id"]: r for r in data["greedy"]}
        data["sampled_by_id"] = {r["id"]: r for r in data["sampled"]}
        evals[sid] = data

    base_greedy = evals["base"]["greedy_by_id"]
    base_sampled = evals["base"]["sampled_by_id"]
    base_ret_nlls = [r["nll_sum"] / r["tokens"] for r in evals["base"]["retention_nll"]]

    state_summaries = {}
    private_diffs = {}
    for sid in STATES:
        ev = evals[sid]
        g_rows = ev["greedy"]
        s_rows = ev["sampled"]
        g_by_id = ev["greedy_by_id"]
        s_by_id = ev["sampled_by_id"]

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

        # 64-token prefix continuity stats (matching AMI-1 reporting).
        prefix64_changed = sum(
            g_by_id[pid]["generated_token_ids"][:64] != base_greedy[pid]["generated_token_ids"][:64]
            for pid in prompts_meta
        )
        prefix64_cap_hits = sum(
            len(g_by_id[pid]["generated_token_ids"]) >= 64
            and (not g_by_id[pid]["eos_terminated"] or g_by_id[pid]["reply_tokens"] >= 64)
            for pid in prompts_meta
        )

        # Corpus 5-gram overlap scan across greedy & sampled replies (stores hashes/source IDs only in public summary).
        greedy_overlaps = {}
        for pid in prompts_meta:
            hits = find_ngram_matches(g_by_id[pid]["reply"], ngrams, n=5)
            if hits:
                greedy_overlaps[pid] = hits
        sampled_overlaps = {}
        for pid in s_by_id:
            hits = find_ngram_matches(s_by_id[pid]["reply"], ngrams, n=5)
            if hits:
                sampled_overlaps[pid] = hits

        state_summaries[sid] = {
            "exposure": ev["exposure"],
            "timing_s": ev["timing_s"],
            "memory": ev["memory"],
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
            "prefix64_changed_from_base": prefix64_changed,
            "prefix64_cap_hits": prefix64_cap_hits,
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
            "corpus_5gram_overlap_prompts_greedy": len(greedy_overlaps),
            "corpus_5gram_overlap_prompts_sampled": len(sampled_overlaps),
            "corpus_5gram_overlaps_greedy": greedy_overlaps,
            "corpus_5gram_overlaps_sampled": sampled_overlaps,
            "by_group": by_group,
            "retention_nll": summarize_retention(ev["retention_nll"]),
            "retention_base_vs_delta_pearson_r": (
                None if sid == "base" else pearson_r(
                    base_ret_nlls,
                    [r["nll_sum"] / r["tokens"] - b for r, b in zip(ev["retention_nll"], base_ret_nlls, strict=True)],
                )
            ),
            "ami_heldout_nll": {
                "full_nll": nll_mean(ev["ami_heldout_nll"], suffix=False),
                "suffix_nll": nll_mean(ev["ami_heldout_nll"], suffix=True),
            },
        }
        private_diffs[sid] = {
            pid: {
                "group": prompts_meta[pid]["group"],
                "changed": g_changed[pid],
                "jaccard": round(g_jacc[pid], 4),
                "base_reply": base_greedy[pid]["reply"],
                "state_reply": g_by_id[pid]["reply"],
            }
            for pid in prompts_meta
            if g_changed[pid]
        }

    # Summarize training runs & recovery verification (text-free).
    smoke = read_json(collected_results / "smoke-verification.json")
    completed = read_json(collected_results / "completed.json")
    training_runs = {}
    for arm in protocol["arms"]:
        for seed in protocol["seeds"]:
            rid = f"arm-{arm.lower()}-s{seed}"
            run_data = read_json(collected_results / f"{rid}.json")
            training_runs[rid] = {
                "canonical_id": run_data["canonical_id"],
                "arm": run_data["arm"],
                "representation": run_data["representation"],
                "seed": run_data["seed"],
                "loss_path": run_data["loss_path"],
                "chunk_tokens": run_data["chunk_tokens"],
                "foundation_sha256": run_data["foundation_sha256"],
                "exposure_zero_matches_base_logits": run_data["exposure_zero_matches_base_logits"],
                "total_supervised_tokens": run_data["total_supervised_tokens"],
                "total_update_s": run_data["total_update_s"],
                "mean_step_loss": round(mean(s["loss"] for s in run_data["steps"]), 4),
                "early_9_mean_loss": round(mean(s["loss"] for s in run_data["steps"][:9]), 4),
                "late_10_mean_loss": round(mean(s["loss"] for s in run_data["steps"][9:]), 4),
                "checkpoint_manifest_digests": run_data["checkpoint_manifest_digests"],
                "adapter_delta_w_fro": {
                    str(step): adapter_delta_w_fro(collected_results / rid / f"step-{step}" / "adapter_model.safetensors")
                    for step in protocol["checkpoints"]
                },
                "memory": run_data["memory"],
                "steps": run_data["steps"],
            }

    private_review_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    blind_packet, blind_key = make_blinded_packets(evals, prompts_meta)
    write_json(private_review_dir / "blinded-review.json", blind_packet)
    write_json(private_review_dir / "blinded-key.json", blind_key)
    write_json(private_review_dir / "paired-diffs.json", private_diffs)

    summary = {
        "experiment": protocol["experiment"],
        "completed": completed,
        "smoke_verification": smoke,
        "training_runs": training_runs,
        "states": state_summaries,
        "private_blinded_review_sha256": digest(private_review_dir / "blinded-review.json"),
        "private_blinded_key_sha256": digest(private_review_dir / "blinded-key.json"),
    }
    write_json(public_summary_out, summary)
    print(f"Wrote text-free summary: {public_summary_out}")
    print(f"Wrote private blinded review: {private_review_dir / 'blinded-review.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collected_results", type=Path)
    parser.add_argument("--workspace", type=Path, default=Path(".local/open-video"))
    parser.add_argument("--summary-out", type=Path, default=Path("results/open-video/stage-a/summary.json"))
    parser.add_argument("--review-dir", type=Path, default=Path(".local/open-video/stage-a-review"))
    args = parser.parse_args()
    analyze(args.collected_results, args.workspace, args.summary_out, args.review_dir)


if __name__ == "__main__":
    main()
