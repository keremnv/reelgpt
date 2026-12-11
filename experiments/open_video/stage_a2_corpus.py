"""Assemble and match the Stage A.2 three-arm thematic corpus (Food/cooking, Science/tech, Mixed)."""

import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
from statistics import mean, median

from experiments.gemma.e01.prepare import encode_window, verify_metadata
from experiments.gemma.validate import json_digest, read_json
from experiments.open_video.stage_a_analyze import trigram_repeat_rate
from experiments.open_video.stage_a1_corpus import ks_statistic
from experiments.open_video.stage_a2_prepare import PROBES, PROTOCOL, STAGE_A2_DIR
from reelgpt.ingest import normalize_for_match
from reelgpt.run import digest, write_json

SELECTION_SEED = "reelgpt-open-video-stage-a2-2026-12-11-v1"
MIN_SPOKEN_TOKENS = 40
MAX_TRIGRAM_REPEAT = 0.65
MAX_PER_CREATOR = 8


def load_prior_rights_index() -> dict[str, dict]:
    index = {}
    for p in (
        Path("results/open-video/commons-audit.json"),
        Path("results/open-video/commons-supplement-audit.json"),
        Path("results/open-video/stage-a1/commons-expansion-audit.json"),
    ):
        if p.is_file():
            for rec in read_json(p).get("records", []):
                index[rec["id"]] = rec
    return index


def locate_observation_file(eid: str, workspace: Path) -> Path | None:
    for sub in ("stage-a2-observations", "stage-a1-observations", "observations"):
        p = workspace / sub / f"{eid}.json"
        if p.is_file():
            return p
    return None


def canonical_creator(rec: dict) -> str:
    artist = (rec.get("artist") or "").strip()
    if artist:
        return artist.splitlines()[0][:80].strip()
    credit = (rec.get("credit") or "").strip()
    if credit:
        return credit.splitlines()[0][:80].strip()
    return f"unknown:{rec['id']}"


def token_stats(values: list[int]) -> dict:
    s = sorted(values)
    n = len(s)
    def pct(p: float) -> int:
        return s[min(n - 1, max(0, int(round(p * (n - 1)))))]
    return {
        "count": n,
        "total": sum(s),
        "min": s[0],
        "p10": pct(0.10),
        "p25": pct(0.25),
        "median": float(median(s)),
        "mean": round(mean(s), 2),
        "p75": pct(0.75),
        "p90": pct(0.90),
        "max": s[-1],
    }


def optimal_length_match(food_items: list[dict], sci_items: list[dict], n: int) -> tuple[list[tuple[dict, dict]], float]:
    """Globally optimal 1-to-1 order-preserving DP matching of n pairs minimizing sum(|log(tok_a) - log(tok_b)|).

    Both inputs are sorted by (supervised_tokens, seeded_tie_break). Because |log(a) - log(b)| is
    Monge on 1D sorted positive values, the optimal bipartite matching of any chosen size-n subsets
    pairs them in sorted order while treating relative length ratios fairly across short and long videos.
    """
    a = sorted(food_items, key=lambda r: (r["supervised_tokens"], json_digest([SELECTION_SEED, "sort", r["id"]])))
    b = sorted(sci_items, key=lambda r: (r["supervised_tokens"], json_digest([SELECTION_SEED, "sort", r["id"]])))
    p, q = len(a), len(b)
    if n > p or n > q:
        raise ValueError(f"Cannot match n={n} pairs from pools of size {p} and {q}")

    inf = 1e12
    # dp[k][i][j] = min cost to match k items from a[:i] and b[:j]; store choice table for exact backtrack.
    # 0 = skip a[i-1], 1 = skip b[j-1], 2 = pair (a[i-1], b[j-1]).
    log_a = [math.log(r["supervised_tokens"]) for r in a]
    log_b = [math.log(r["supervised_tokens"]) for r in b]
    prev = [[0.0] * (q + 1) for _ in range(p + 1)]
    choices = []
    for k in range(1, n + 1):
        curr = [[inf] * (q + 1) for _ in range(p + 1)]
        ch = [bytearray(q + 1) for _ in range(p + 1)]
        for i in range(k, p + 1):
            la = log_a[i - 1]
            row_curr = curr[i]
            row_up = curr[i - 1]
            row_prev = prev[i - 1]
            row_ch = ch[i]
            for j in range(k, q + 1):
                best = row_up[j]
                act = 0
                if row_curr[j - 1] < best:
                    best = row_curr[j - 1]
                    act = 1
                cand = row_prev[j - 1] + abs(la - log_b[j - 1])
                if cand < best:
                    best = cand
                    act = 2
                row_curr[j] = best
                row_ch[j] = act
        choices.append(ch)
        prev = curr

    pairs = []
    i, j = p, q
    for k in range(n, 0, -1):
        ch = choices[k - 1]
        while True:
            act = ch[i][j]
            if act == 2:
                pairs.append((a[i - 1], b[j - 1]))
                i -= 1
                j -= 1
                break
            elif act == 0:
                i -= 1
            else:
                j -= 1
    pairs.reverse()
    return pairs, round(prev[p][q], 6)


def build_balanced_order(pairs: list[tuple[dict, dict]]) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Order Arms A & B in locked length-matched pairs and build strictly interleaved Arm C.

    Pairs are sorted by mean token length, grouped into adjacent strata, and assigned evenly
    across early and late halves so BOTH midpoint (N/2) and final (N) cumulative supervised
    tokens match tightly across Arms A, B, and C.
    """
    n = len(pairs)
    if n % 4 != 0:
        raise ValueError(f"Expected n to be a multiple of 4 for symmetric halves in Arm C, got {n}")
    half = n // 2

    ranked = sorted(
        pairs,
        key=lambda pr: ((pr[0]["supervised_tokens"] + pr[1]["supervised_tokens"]) / 2.0,
                        json_digest([SELECTION_SEED, "rank", pr[0]["id"], pr[1]["id"]])),
    )

    # Split into early/late balanced strata for Arms A & B so midpoint tokens match closely.
    early_pairs, late_pairs = [], []
    for idx in range(0, n, 2):
        p0, p1 = ranked[idx], ranked[idx + 1]
        if (idx // 2) % 2 == 0:
            early_pairs.append(p0)
            late_pairs.append(p1)
        else:
            early_pairs.append(p1)
            late_pairs.append(p0)

    early_pairs.sort(key=lambda pr: json_digest([SELECTION_SEED, "ab-early", pr[0]["id"], pr[1]["id"]]))
    late_pairs.sort(key=lambda pr: json_digest([SELECTION_SEED, "ab-late", pr[0]["id"], pr[1]["id"]]))
    ordered_pairs = early_pairs + late_pairs
    arm_a = [pr[0] for pr in ordered_pairs]
    arm_b = [pr[1] for pr in ordered_pairs]

    # Stratified selection for Arm C: pick N/2 Food from Arm A and N/2 SciTech from Arm B
    # across adjacent length strata so Arm C's token distribution spans the exact same quantiles.
    c_food, c_sci = [], []
    for idx in range(0, n, 2):
        p0, p1 = ranked[idx], ranked[idx + 1]
        if (idx // 2) % 2 == 0:
            c_food.append(p0[0])
            c_sci.append(p1[1])
        else:
            c_food.append(p1[0])
            c_sci.append(p0[1])

    # Pair Arm C's N/2 food and N/2 scitech by sorted length into N/2 balanced duos,
    # then stratify duos into early/late halves and emit strictly interleaved (Food, SciTech, ...).
    c_food_sorted = sorted(c_food, key=lambda r: (r["supervised_tokens"], r["id"]))
    c_sci_sorted = sorted(c_sci, key=lambda r: (r["supervised_tokens"], r["id"]))
    c_duos = list(zip(c_food_sorted, c_sci_sorted, strict=True))
    c_early, c_late = [], []
    for idx in range(0, half, 2):
        d0, d1 = c_duos[idx], c_duos[idx + 1]
        if (idx // 2) % 2 == 0:
            c_early.append(d0)
            c_late.append(d1)
        else:
            c_early.append(d1)
            c_late.append(d0)
    c_early.sort(key=lambda pr: json_digest([SELECTION_SEED, "c-early", pr[0]["id"], pr[1]["id"]]))
    c_late.sort(key=lambda pr: json_digest([SELECTION_SEED, "c-late", pr[0]["id"], pr[1]["id"]]))

    arm_c = []
    for f_rec, s_rec in c_early + c_late:
        arm_c.append(f_rec)
        arm_c.append(s_rec)

    overlap_info = {
        "arm_c_food_from_arm_a_count": len(c_food),
        "arm_c_scitech_from_arm_b_count": len(c_sci),
        "arm_c_food_ids": [r["id"] for r in arm_c if r["theme"] == "food"],
        "arm_c_scitech_ids": [r["id"] for r in arm_c if r["theme"] == "scitech"],
        "interleaving_pattern": "strict_alternating_food_then_scitech_per_duo",
        "first_half_theme_counts": dict(Counter(r["theme"] for r in arm_c[:half])),
        "second_half_theme_counts": dict(Counter(r["theme"] for r in arm_c[half:])),
    }
    return arm_a, arm_b, arm_c, overlap_info


def assemble_stage_a2(workspace: Path, model_dir: Path, output_dir: Path, target_n: int | None = None):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    audit_doc = read_json(output_dir / "rights-audit.json")
    prior_rights = load_prior_rights_index()
    context = verify_metadata(model_dir)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(model_dir / "tokenizer.json"),
        bos_token="<bos>",
        eos_token="<eos>",
    )

    # Gather all audited-eligible Stage A.2 candidates (new + reused Stage A/A.1).
    raw_candidates = []
    for rec in audit_doc["records"]:
        if rec["status"] == "eligible":
            raw_candidates.append(("new", rec["theme"], rec))
    for theme, eids in audit_doc["reused_existing_eligible"].items():
        for eid in eids:
            if eid not in prior_rights:
                raise ValueError(f"Reused Stage A/A.1 eligible ID missing from prior audits: {eid}")
            rec = dict(prior_rights[eid])
            rec["theme"] = theme
            rec["cohort"] = "reused_stage_a_a1"
            raw_candidates.append(("reused", theme, rec))

    valid_by_theme = {"food": [], "scitech": []}
    exclusions = []
    seen_norm_hashes = {}

    for origin, theme, rec in raw_candidates:
        eid = rec["id"]
        obs_path = locate_observation_file(eid, workspace)
        if obs_path is None:
            exclusions.append({"id": eid, "theme": theme, "reason": "observation_not_extracted"})
            continue
        obs = read_json(obs_path)
        proc = obs["processed"]
        text = (proc["representations"].get("concat") or "").strip()
        if not text or not proc.get("has_text"):
            exclusions.append({"id": eid, "theme": theme, "reason": "textless_empty"})
            continue
        lang = proc.get("language") or rec.get("language_evidence")
        if lang != "en":
            exclusions.append({"id": eid, "theme": theme, "language": lang, "reason": "non_english_detected"})
            continue
        rep3 = trigram_repeat_rate(text)
        if rep3 > MAX_TRIGRAM_REPEAT:
            exclusions.append({"id": eid, "theme": theme, "trigram_repeat_rate": round(rep3, 4), "reason": "asr_loop_artifact"})
            continue
        raw_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(raw_ids) > context - 2:
            exclusions.append({"id": eid, "theme": theme, "raw_tokens": len(raw_ids), "reason": "exceeds_context_requires_segmentation"})
            continue
        ex = encode_window(text, tokenizer, context - 2, context)
        sup_tok = ex["supervised_tokens"]
        if sup_tok < MIN_SPOKEN_TOKENS:
            exclusions.append({"id": eid, "theme": theme, "supervised_tokens": sup_tok, "reason": f"minimal_speech_under_{MIN_SPOKEN_TOKENS}_tokens"})
            continue
        norm_hash = hashlib.sha256(normalize_for_match(text).encode()).hexdigest()
        if norm_hash in seen_norm_hashes:
            exclusions.append({"id": eid, "theme": theme, "duplicate_of": seen_norm_hashes[norm_hash], "reason": "exact_text_duplicate"})
            continue
        seen_norm_hashes[norm_hash] = eid

        creator = canonical_creator(rec)
        valid_by_theme[theme].append({
            "id": eid,
            "theme": theme,
            "origin": origin,
            "cohort": rec.get("cohort"),
            "source": rec.get("source", "Wikimedia Commons"),
            "source_id": rec.get("source_id"),
            "title": rec.get("title"),
            "page_url": rec.get("page_url"),
            "asset_url": rec.get("asset_url"),
            "publication_date": rec.get("publication_date"),
            "artist": creator,
            "media_licence": rec.get("media_licence"),
            "media_licence_url": rec.get("media_licence_url"),
            "duration_s": proc["media"].get("duration_s") or rec.get("duration_s"),
            "language": lang,
            "approved_channels": obs.get("approved_channels", ["asr"]),
            "trigram_repeat_rate": round(rep3, 4),
            "sequence_tokens": len(ex["input_ids"]),
            "supervised_tokens": sup_tok,
            "concat_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "private_observation_file": str(obs_path.relative_to(workspace)),
            "private_observation_file_sha256": digest(obs_path),
            "_concat_text": text,
        })

    # Apply deterministic creator cap so no single narrator dominates a thematic arm.
    capped_by_theme = {}
    for theme in ("food", "scitech"):
        by_creator = {}
        for item in valid_by_theme[theme]:
            by_creator.setdefault(item["artist"], []).append(item)
        kept = []
        for creator, items in sorted(by_creator.items()):
            items.sort(key=lambda r: json_digest([SELECTION_SEED, "creator-cap", r["id"]]))
            kept.extend(items[:MAX_PER_CREATOR])
            for dropped in items[MAX_PER_CREATOR:]:
                exclusions.append({
                    "id": dropped["id"],
                    "theme": theme,
                    "artist": creator,
                    "supervised_tokens": dropped["supervised_tokens"],
                    "reason": f"creator_cap_max_{MAX_PER_CREATOR}",
                })
        capped_by_theme[theme] = kept

    food_pool = capped_by_theme["food"]
    sci_pool = capped_by_theme["scitech"]
    max_n_mult4 = min(68, (min(len(food_pool), len(sci_pool)) // 4) * 4)
    if max_n_mult4 < 16:
        raise ValueError(f"Insufficient valid spoken videos: food={len(food_pool)}, scitech={len(sci_pool)}")

    # Choose largest multiple-of-4 N <= max_n_mult4 with tight A-vs-B cumulative token parity (<= 2.5%),
    # unless explicitly specified via --target-n.
    chosen_n = None
    chosen_pairs = None
    candidate_ns = [target_n] if target_n is not None else list(range(max_n_mult4, 12, -4))
    diagnostics_by_n = []
    for n in candidate_ns:
        if n > min(len(food_pool), len(sci_pool)) or n % 4 != 0:
            continue
        pairs, l1 = optimal_length_match(food_pool, sci_pool, n)
        tok_a = sum(pr[0]["supervised_tokens"] for pr in pairs)
        tok_b = sum(pr[1]["supervised_tokens"] for pr in pairs)
        rel_diff = abs(tok_a - tok_b) / ((tok_a + tok_b) / 2.0) * 100.0
        ks_ab = ks_statistic([pr[0]["supervised_tokens"] for pr in pairs], [pr[1]["supervised_tokens"] for pr in pairs])
        diagnostics_by_n.append({
            "n": n, "tok_a": tok_a, "tok_b": tok_b,
            "rel_diff_pct": round(rel_diff, 3), "ks_ab": round(ks_ab, 4), "log_l1_sum": l1,
        })
        if chosen_n is None and (target_n is not None or (rel_diff <= 2.5 and ks_ab <= 0.15)):
            chosen_n = n
            chosen_pairs = pairs
            break
    if chosen_n is None:
        # Fall back to best rel_diff among valid Ns
        best_diag = min(diagnostics_by_n, key=lambda d: (d["rel_diff_pct"], -d["n"]))
        chosen_n = best_diag["n"]
        chosen_pairs, _ = optimal_length_match(food_pool, sci_pool, chosen_n)

    arm_a, arm_b, arm_c, overlap_info = build_balanced_order(chosen_pairs)
    midpoint = chosen_n // 2
    checkpoints = [midpoint, chosen_n]

    selected_ids = {r["id"] for r in arm_a} | {r["id"] for r in arm_b}
    for theme, pool in (("food", food_pool), ("scitech", sci_pool)):
        for item in pool:
            if item["id"] not in selected_ids:
                exclusions.append({
                    "id": item["id"],
                    "theme": theme,
                    "supervised_tokens": item["supervised_tokens"],
                    "reason": "unselected_by_optimal_length_matching_cap",
                })

    # Write private representations (only for unique selected items across A union B).
    unique_selected = sorted({r["id"]: r for r in (*arm_a, *arm_b)}.values(), key=lambda r: r["id"])
    private_reps = [
        {
            "id": r["id"],
            "theme": r["theme"],
            "concat_sha256": r["concat_sha256"],
            "supervised_tokens": r["supervised_tokens"],
            "concat": r["_concat_text"],
        }
        for r in unique_selected
    ]
    reps_path = workspace / "stage-a2-representations.json"
    write_json(reps_path, private_reps)
    reps_sha = digest(reps_path)

    def public_records(arm_list: list[dict]) -> list[dict]:
        out = []
        cum = 0
        for idx, r in enumerate(arm_list, 1):
            cum += r["supervised_tokens"]
            row = {k: v for k, v in r.items() if k != "_concat_text"}
            row["exposure_index"] = idx
            row["cumulative_supervised_tokens"] = cum
            out.append(row)
        return out

    arms_meta = {}
    for code, label, arm_list in (
        ("A", "food_cooking", arm_a),
        ("B", "science_tech", arm_b),
        ("C", "mixed_interleaved", arm_c),
    ):
        recs = public_records(arm_list)
        toks = [r["supervised_tokens"] for r in recs]
        seqs = [r["sequence_tokens"] for r in recs]
        arms_meta[code] = {
            "label": label,
            "total_experiences": len(recs),
            "unique_creators": len({r["artist"] for r in recs}),
            "theme_counts": dict(Counter(r["theme"] for r in recs)),
            "language_counts": dict(Counter(r["language"] for r in recs)),
            "licence_counts": dict(Counter(r["media_licence"] for r in recs)),
            "duration_s_median": round(median(r["duration_s"] for r in recs if r["duration_s"]), 1),
            "duration_s_mean": round(mean(r["duration_s"] for r in recs if r["duration_s"]), 1),
            "checkpoint_supervised_tokens": {
                str(cp): sum(toks[:cp]) for cp in checkpoints
            },
            "token_distribution": token_stats(toks),
            "sequence_token_distribution": token_stats(seqs),
            "max_sequence_tokens": max(seqs),
            "exposure_order": [r["id"] for r in recs],
            "records": recs,
        }

    # Build quantitative matching report.
    a_toks = [r["supervised_tokens"] for r in arm_a]
    b_toks = [r["supervised_tokens"] for r in arm_b]
    c_toks = [r["supervised_tokens"] for r in arm_c]
    cp_match = {}
    for cp in checkpoints:
        ta, tb, tc = sum(a_toks[:cp]), sum(b_toks[:cp]), sum(c_toks[:cp])
        avg = (ta + tb + tc) / 3.0
        max_spread_pct = (max(ta, tb, tc) - min(ta, tb, tc)) / avg * 100.0
        cp_match[str(cp)] = {
            "arm_a_tokens": ta,
            "arm_b_tokens": tb,
            "arm_c_tokens": tc,
            "a_minus_b_tokens": ta - tb,
            "c_minus_ab_mean_tokens": round(tc - (ta + tb) / 2.0, 1),
            "max_three_arm_spread_pct": round(max_spread_pct, 3),
        }

    pair_abs_diffs = [abs(a["supervised_tokens"] - b["supervised_tokens"]) for a, b in chosen_pairs]
    matching_report = {
        "experiment": "gemma-open-video-stage-a2",
        "selection_seed": SELECTION_SEED,
        "experiences_per_arm": chosen_n,
        "checkpoints": checkpoints,
        "checkpoints_token_parity": cp_match,
        "sequence_length_ks": {
            "a_vs_b": round(ks_statistic(a_toks, b_toks), 4),
            "a_vs_c": round(ks_statistic(a_toks, c_toks), 4),
            "b_vs_c": round(ks_statistic(b_toks, c_toks), 4),
        },
        "paired_ab_token_diff": {
            "median_abs_diff": median(pair_abs_diffs),
            "mean_abs_diff": round(mean(pair_abs_diffs), 2),
            "max_abs_diff": max(pair_abs_diffs),
        },
        "language_parity": {arm: arms_meta[arm]["language_counts"] for arm in ("A", "B", "C")},
        "creator_diversity": {arm: arms_meta[arm]["unique_creators"] for arm in ("A", "B", "C")},
        "duration_s_median": {arm: arms_meta[arm]["duration_s_median"] for arm in ("A", "B", "C")},
        "arm_c_overlap": overlap_info,
        "n_search_diagnostics": diagnostics_by_n,
    }

    selection_doc = {
        "experiment": "gemma-open-video-stage-a2",
        "selection_seed": SELECTION_SEED,
        "min_spoken_tokens": MIN_SPOKEN_TOKENS,
        "max_trigram_repeat": MAX_TRIGRAM_REPEAT,
        "max_per_creator": MAX_PER_CREATOR,
        "raw_eligible_candidate_counts": {
            "food": sum(1 for _, t, _ in raw_candidates if t == "food"),
            "scitech": sum(1 for _, t, _ in raw_candidates if t == "scitech"),
        },
        "valid_after_hygiene_and_creator_cap": {
            "food": len(food_pool),
            "scitech": len(sci_pool),
        },
        "selected_per_arm": chosen_n,
        "unique_selected_experiences": len(unique_selected),
        "exclusion_counts": dict(Counter(e["reason"] for e in exclusions)),
        "exclusions": exclusions,
        "arm_c_overlap": overlap_info,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "selection.json", selection_doc)
    write_json(output_dir / "matching-report.json", matching_report)

    corpus_doc = {
        "experiment": "gemma-open-video-stage-a2",
        "selection_seed": SELECTION_SEED,
        "selection_sha256": digest(output_dir / "selection.json"),
        "private_representations_sha256": reps_sha,
        "representation": "concat",
        "experiences_per_arm": chosen_n,
        "unique_experiences_total": len(unique_selected),
        "checkpoints": checkpoints,
        "arm_c_overlap": overlap_info,
        "arms": arms_meta,
    }
    write_json(output_dir / "corpus.json", corpus_doc)

    # Lock stage_a2_protocol.json with exact greedy_batch_order sorted longest-to-shortest prompt tokens!
    probes = read_json(PROBES)
    chat_tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    sys_msg = probes["system_message"]
    prompt_lengths = []
    sampled_count = 0
    prompted_assoc_ids = []
    for gname, rows in probes["prompts"].items():
        for row in rows:
            ids = chat_tok.apply_chat_template(
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": row["prompt"]}],
                tokenize=True, add_generation_prompt=True, enable_thinking=False,
            )
            if isinstance(ids, dict):
                ids = ids["input_ids"]
            prompt_lengths.append((-len(ids), row["id"]))
            if row.get("sample"):
                sampled_count += 1
            if row.get("prompted_association_only"):
                prompted_assoc_ids.append(row["id"])
    greedy_batch_order = [pid for _, pid in sorted(prompt_lengths)]
    greedy_count = len(greedy_batch_order)
    total_states = 1 + 3 * 2 * len(checkpoints)  # base + 3 arms * 2 seeds * 2 checkpoints = 13

    protocol_doc = {
        "experiment": "gemma-open-video-stage-a2",
        "version": "1.0",
        "arms": {
            "A": "food_cooking",
            "B": "science_tech",
            "C": "mixed_interleaved",
        },
        "seeds": [42, 43],
        "checkpoints": checkpoints,
        "expected_exposures": chosen_n,
        "expected_supervised_tokens": {
            arm: {
                **{f"cp_{cp}": arms_meta[arm]["checkpoint_supervised_tokens"][str(cp)] for cp in checkpoints},
                "max_sequence_tokens": arms_meta[arm]["max_sequence_tokens"],
            }
            for arm in ("A", "B", "C")
        },
        "loss": "reelgpt.gemma_loss.gemma_causal_loss",
        "chunk_tokens": 512,
        "replay": False,
        "fresh_from_foundation": True,
        "exposure_order_kind": "seeded_stratified_length_matched_thematic_intake_order",
        "smoke": {
            "windows": 4,
            "cut": 2,
            "seed": 42,
            "comparison": "exact",
            "peak_reserved_limit_gib": 18,
        },
        "evaluation": {
            "attention": "sdpa",
            "batch_size": 16,
            "max_new_tokens": 512,
            "expected_total_states": total_states,
            "expected_greedy_prompts": greedy_count,
            "expected_sampled_prompts": sampled_count,
            "expected_total_generations": total_states * (greedy_count + sampled_count),
            "prompted_association_ids": sorted(prompted_assoc_ids),
            "greedy_batch_order": greedy_batch_order,
        },
        "lora_architecture_frozen": True,
        "dedicated_safety_privacy_objective": False,
    }
    write_json(PROTOCOL, protocol_doc)

    print(f"Assembled Stage A.2 corpus: N={chosen_n} experiences/arm (checkpoints={checkpoints})")
    print(f"Valid after hygiene+cap: food={len(food_pool)}, scitech={len(sci_pool)}")
    print(f"Checkpoint token parity: {cp_match}")
    print(f"KS stats: {matching_report['sequence_length_ks']} | paired median abs diff: {median(pair_abs_diffs)} tokens")
    print(f"Locked protocol -> {PROTOCOL} ({total_states} states, {total_states * (greedy_count + sampled_count)} generations)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(".local/open-video"))
    parser.add_argument("--model-dir", type=Path, default=Path(".local/gemma-g0-metadata"))
    parser.add_argument("--output-dir", type=Path, default=STAGE_A2_DIR)
    parser.add_argument("--target-n", type=int, default=None)
    args = parser.parse_args()
    assemble_stage_a2(args.workspace, args.model_dir, args.output_dir, target_n=args.target_n)


if __name__ == "__main__":
    main()
