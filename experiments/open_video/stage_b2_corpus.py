"""Assemble, verify, and match the Stage B.2 prefix-preserving Food/Cooking & Science/Technology corpus."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
from statistics import mean, median

from experiments.gemma.e01.prepare import encode_window, verify_metadata
from experiments.gemma.validate import json_digest, read_json
from experiments.open_video.ingest import VALIDATED_L4_MAX_TOKENS
from experiments.open_video.stage_a_analyze import trigram_repeat_rate
from experiments.open_video.stage_a1_corpus import ks_statistic
from experiments.open_video.stage_a2_corpus import (
    canonical_creator,
    load_prior_rights_index,
    token_stats,
)
from reelgpt.ingest import flag_accidental_duplicates, normalize_for_match, token_jaccard
from reelgpt.run import digest, write_json

SELECTION_SEED = "reelgpt-open-video-stage-b2-v1"
MIN_SPOKEN_TOKENS = 40
MAX_TRIGRAM_REPEAT = 0.65
MAX_PER_CREATOR = 10
MIN_FLOOR_N = 52
PRIMARY_TARGET_N = 64
STRETCH_TARGET_N = 80

EXPECTED_PREFIX_FOOD_SHA256 = "16c9075472f89ed61357150d02d81b2a89bd1640986dd65475a2b44294afdabb"
EXPECTED_PREFIX_SCITECH_SHA256 = "8dba643a13682554899c1dfe208fca6858be74d41460035403910f06190e6a8e"
EXPECTED_PREFIX_FOOD_TOKENS = 21584
EXPECTED_PREFIX_SCITECH_TOKENS = 21558

STAGE_A2_DIR = Path("results/open-video/stage-a2")
STAGE_B2_DIR = Path("results/open-video/stage-b2")


def locate_observation_file(eid: str, workspace: Path) -> Path | None:
    for sub in ("stage-b2-observations", "stage-a2-observations", "stage-a1-observations", "observations"):
        p = workspace / sub / f"{eid}.json"
        if p.is_file():
            return p
    return None


def load_all_prior_rights() -> dict[str, dict]:
    index = load_prior_rights_index()
    a2_audit = STAGE_A2_DIR / "rights-audit.json"
    if a2_audit.is_file():
        for rec in read_json(a2_audit).get("records", []):
            index[rec["id"]] = rec
    return index


def optimal_length_match_seeded(
    food_items: list[dict], sci_items: list[dict], n: int, seed: str = SELECTION_SEED
) -> tuple[list[tuple[dict, dict]], float]:
    """Order-preserving 1-to-1 log-length DP minimizing sum(|log(tok_f) - log(tok_s)|)."""
    a = sorted(food_items, key=lambda r: (r["supervised_tokens"], json_digest([seed, "sort-f", r["id"]])))
    b = sorted(sci_items, key=lambda r: (r["supervised_tokens"], json_digest([seed, "sort-s", r["id"]])))
    p, q = len(a), len(b)
    if n > p or n > q:
        raise ValueError(f"Cannot match n={n} pairs from pools of size {p} and {q}")

    inf = 1e12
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


def order_appended_pairs(
    pairs: list[tuple[dict, dict]], seed: str = SELECTION_SEED
) -> tuple[list[dict], list[dict]]:
    """Stratify appended pairs into early-append and late-append halves so midpoint and final tokens match tightly."""
    n = len(pairs)
    if n % 2 != 0:
        raise ValueError(f"Expected even append count, got {n}")
    ranked = sorted(
        pairs,
        key=lambda pr: (
            (pr[0]["supervised_tokens"] + pr[1]["supervised_tokens"]) / 2.0,
            json_digest([seed, "rank", pr[0]["id"], pr[1]["id"]]),
        ),
    )
    early_pairs, late_pairs = [], []
    for idx in range(0, n, 2):
        p0, p1 = ranked[idx], ranked[idx + 1]
        if (idx // 2) % 2 == 0:
            early_pairs.append(p0)
            late_pairs.append(p1)
        else:
            early_pairs.append(p1)
            late_pairs.append(p0)

    early_pairs.sort(key=lambda pr: json_digest([seed, "append-early", pr[0]["id"], pr[1]["id"]]))
    late_pairs.sort(key=lambda pr: json_digest([seed, "append-late", pr[0]["id"], pr[1]["id"]]))
    ordered = early_pairs + late_pairs
    return [pr[0] for pr in ordered], [pr[1] for pr in ordered]


def classify_subtopic(theme: str, title: str) -> str:
    tl = title.lower()
    if theme == "food":
        if any(k in tl for k in ("cake", "cookie", "bread", "pie", "tart", "baking", "icing", "pastry", "dessert", "sweet", "chocolate", "cheesecake")):
            return "baking_and_desserts"
        if any(k in tl for k in ("coffee", "espresso", "tea", "whisky", "bourbon", "beer", "brewing", "distill", "syphon", "ipa")):
            return "beverages_and_brewing"
        if any(k in tl for k in ("soup", "stew", "curry", "noodle", "pasta", "rice", "jollof", "biryani", "dim sum", "sushi", "burger", "pizza", "taco", "sandwich", "runza", "egg", "chicken", "beef", "lamb", "pork", "duck", "rabbit", "squab", "mutton", "potato", "salad", "sauce", "chaat", "akara", "moimoi", "tuwo", "koko", "kothu", "poffertjes", "onigiri", "banh mi", "wrap", "beans", "meatball")):
            return "dishes_and_cooking_demos"
        if any(k in tl for k in ("cheese", "ferment", "koji", "spice", "garlic", "knife", "sous vide", "dry aging", "aging", "parmesan", "hoshigaki")):
            return "techniques_and_ingredients"
        return "food_culture_nutrition_and_systems"
    else:
        if any(k in tl for k in ("linux", "python", "javascript", "chrome", "git", "ubuntu", "kubuntu", "software", "programming", "code", "d3.js", "raspberry pi", "terminal", "workflow", "algorithm", "ai", "generative", "philosophers", "scholia", "x2go")):
            return "computing_software_and_ai"
        if any(k in tl for k in ("black hole", "star", "planet", "solar", "galaxy", "telescope", "space", "astron", "eso", "orbit", "gravity", "eclipse", "spectra")):
            return "astronomy_and_space"
        if any(k in tl for k in ("crispr", "dna", "rna", "gene", "protein", "cell", "bio", "microscope", "disease", "anemia", "carcinoma", "diabetes", "ebola", "sars", "antibiotic", "tissue", "nettle", "mycelium", "electromyography", "mri", "nobel", "plos", "eisen", "duck", "zooms", "openworm", "medicine")):
            return "biology_and_medicine"
        if any(k in tl for k in ("engineer", "battery", "laser", "clock", "can", "molding", "diaper", "bird", "nerf", "music box", "bike", "geoengineering", "photocatalysis", "nanoparticle", "plasma", "coil", "fresnel", "lens", "optics")):
            return "engineering_and_applied_tech"
        return "physics_chemistry_and_systems"


def assemble_stage_b2(
    workspace: Path,
    model_dir: Path,
    output_dir: Path,
    target_n: int | None = None,
    max_per_creator: int = MAX_PER_CREATOR,
) -> dict:
    from transformers import PreTrainedTokenizerFast

    audit_doc = read_json(output_dir / "rights-audit.json")
    a2_corpus = read_json(STAGE_A2_DIR / "corpus.json")
    a2_reps_path = workspace / "stage-a2-representations.json"
    if digest(a2_reps_path) != a2_corpus["private_representations_sha256"]:
        raise ValueError("Stage A.2 private_representations_sha256 mismatch — immutable prefix corrupted!")
    a2_reps_by_id = {row["id"]: row for row in read_json(a2_reps_path)}

    context = verify_metadata(model_dir)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(model_dir / "tokenizer.json"),
        bos_token="<bos>",
        eos_token="<eos>",
    )

    # 1. Recover and bit-exact verify Stage A.2 immutable 1..32 prefixes for Food (Arm A) and Sci/Tech (Arm B).
    prefix_by_theme: dict[str, list[dict]] = {}
    prefix_examples: dict[str, list[dict]] = {}
    seen_ids: set[str] = set()
    seen_source_ids: set[int] = set()
    seen_sha1s: set[str] = set()
    seen_norm_hashes: dict[str, str] = {}
    seen_texts: dict[str, str] = {}
    prior_rights = load_all_prior_rights()

    for arm_code, theme, exp_sha, exp_tok in (
        ("A", "food", EXPECTED_PREFIX_FOOD_SHA256, EXPECTED_PREFIX_FOOD_TOKENS),
        ("B", "scitech", EXPECTED_PREFIX_SCITECH_SHA256, EXPECTED_PREFIX_SCITECH_TOKENS),
    ):
        recs = a2_corpus["arms"][arm_code]["records"]
        if len(recs) != 32:
            raise ValueError(f"Expected 32 Stage A.2 prefix records for {theme}, got {len(recs)}")
        pref_list = []
        pref_exs = []
        for r in recs:
            eid = r["id"]
            rep_row = a2_reps_by_id[eid]
            text = rep_row["concat"]
            if hashlib.sha256(text.encode()).hexdigest() != r["concat_sha256"]:
                raise ValueError(f"Stage A.2 prefix concat_sha256 mismatch on {eid}")
            ex = encode_window(text, tokenizer, context - 2, context)
            if ex["supervised_tokens"] != r["supervised_tokens"] or len(ex["input_ids"]) != r["sequence_tokens"]:
                raise ValueError(f"Stage A.2 prefix token count mismatch on {eid}")
            pref_exs.append(ex)

            seen_ids.add(eid)
            if r.get("source_id") is not None:
                seen_source_ids.add(int(r["source_id"]))
            pr = prior_rights.get(eid, {})
            if pr.get("file_sha1"):
                seen_sha1s.add(pr["file_sha1"])
            nh = hashlib.sha256(normalize_for_match(text).encode()).hexdigest()
            seen_norm_hashes[nh] = eid
            seen_texts[eid] = text

            obs_path = workspace / r["private_observation_file"]
            obs = read_json(obs_path) if obs_path.is_file() else {}
            proc = obs.get("processed", {})
            item = dict(r)
            item["segment_role"] = "immutable_stage_a2_prefix"
            item["subtopic"] = classify_subtopic(theme, r.get("title") or "")
            item["file_sha1"] = pr.get("file_sha1")
            item["has_full_multichannel_obs"] = False
            item["_concat_text"] = text
            item["_labelled_text"] = (proc.get("representations") or {}).get("labelled")
            item["_temporal_text"] = (proc.get("representations") or {}).get("temporal")
            pref_list.append(item)

        actual_sha = json_digest(pref_exs)
        actual_tok = sum(e["supervised_tokens"] for e in pref_exs)
        if actual_sha != exp_sha or actual_tok != exp_tok:
            raise ValueError(
                f"Immutable Stage A.2 {theme} prefix verification FAILED: "
                f"sha={actual_sha} (expected {exp_sha}), tok={actual_tok} (expected {exp_tok})"
            )
        prefix_by_theme[theme] = pref_list
        prefix_examples[theme] = pref_exs

    print(
        f"Verified immutable Stage A.2 prefixes: "
        f"Food=32 ({EXPECTED_PREFIX_FOOD_TOKENS} tok, {EXPECTED_PREFIX_FOOD_SHA256[:12]}...), "
        f"SciTech=32 ({EXPECTED_PREFIX_SCITECH_TOKENS} tok, {EXPECTED_PREFIX_SCITECH_SHA256[:12]}...)"
    )

    # 2. Gather ALL append candidates (reused Stage A.2 unused + reused Stage A/A.1 + new Stage B.2 eligible)
    #    and build comprehensive extraction statistics across all 170 new full-pipeline extractions!
    raw_append_candidates: list[tuple[str, str, dict]] = []
    for theme, eids in audit_doc["reused_stage_a2_unused_eligible"].items():
        for eid in eids:
            if eid in seen_ids:
                continue
            rec = dict(prior_rights[eid])
            rec["theme"] = theme
            rec["cohort"] = "reused_stage_a2_unused"
            rec["pool_origin"] = "stage_a2_unused_extracted"
            raw_append_candidates.append(("reused_stage_a2", theme, rec))
    for theme, eids in audit_doc["reused_stage_a_a1_eligible"].items():
        for eid in eids:
            if eid in seen_ids:
                continue
            rec = dict(prior_rights[eid])
            rec["theme"] = theme
            rec["cohort"] = "reused_stage_a_a1"
            rec["pool_origin"] = "stage_a_a1_prior_extracted"
            raw_append_candidates.append(("reused_stage_a_a1", theme, rec))
    for rec in audit_doc["records"]:
        if rec["status"] == "eligible":
            raw_append_candidates.append(("new_stage_b2", rec["theme"], rec))

    # Full extraction stats for all 170 newly ingested Stage B.2 records (ASR, OCR, Subtitles, Temporal, Dedup)
    b2_full_records_for_dedup = []
    ext_stats = {
        "new_stage_b2_eligible_total": 0,
        "new_stage_b2_extracted_ok": 0,
        "new_stage_b2_extraction_errors": 0,
        "new_stage_b2_missing_or_download_failed": 0,
        "by_theme": {
            "food": Counter(),
            "scitech": Counter(),
        },
        "asr_detected_languages": Counter(),
        "asr_filtered_reasons": Counter(),
        "channels": {
            "asr_nonempty_count": 0,
            "ocr_raw_nonempty_count": 0,
            "ocr_kept_nonempty_count": 0,
            "subtitles_nonempty_count": 0,
            "full_has_text_count": 0,
            "asr_scoped_has_text_count": 0,
            "temporal_representation_nonempty_count": 0,
            "labelled_representation_nonempty_count": 0,
            "total_ocr_raw_observations": 0,
            "total_ocr_kept_observations": 0,
            "total_ocr_persistent_overlays": 0,
            "total_ocr_suppressed_duplicates": 0,
            "total_ocr_suppressed_speech_echoes": 0,
            "total_ocr_suppressed_low_conf_or_other": 0,
            "total_asr_segments": 0,
            "total_asr_suppressed_overlap": 0,
            "total_subtitle_cues": 0,
            "total_subtitle_asr_suppressed": 0,
        },
        "extraction_failures": [],
    }

    valid_by_theme: dict[str, list[dict]] = {"food": [], "scitech": []}
    exclusions: list[dict] = []

    for origin, theme, rec in raw_append_candidates:
        eid = rec["id"]
        is_new = origin == "new_stage_b2"
        if is_new:
            ext_stats["new_stage_b2_eligible_total"] += 1
            ext_stats["by_theme"][theme]["eligible"] += 1

        obs_path = locate_observation_file(eid, workspace)
        if obs_path is None:
            if is_new:
                ext_stats["new_stage_b2_missing_or_download_failed"] += 1
                ext_stats["by_theme"][theme]["missing_or_download_failed"] += 1
                ext_stats["extraction_failures"].append({"id": eid, "theme": theme, "reason": "observation_not_extracted"})
            exclusions.append({"id": eid, "theme": theme, "origin": origin, "reason": "observation_not_extracted"})
            continue

        obs = read_json(obs_path)
        if obs.get("extraction_error") or obs.get("processed") is None:
            if is_new:
                ext_stats["new_stage_b2_extraction_errors"] += 1
                ext_stats["by_theme"][theme]["extraction_error"] += 1
                ext_stats["extraction_failures"].append({"id": eid, "theme": theme, "reason": "extraction_error", "error": obs.get("extraction_error")})
            exclusions.append({"id": eid, "theme": theme, "origin": origin, "reason": "extraction_error"})
            continue

        proc = obs["processed"]
        full_proc = obs.get("full_processed") or proc

        if is_new:
            ext_stats["new_stage_b2_extracted_ok"] += 1
            ext_stats["by_theme"][theme]["extracted_ok"] += 1
            b2_full_records_for_dedup.append(full_proc)

            asr = full_proc["extraction"]["asr"]
            ocr = full_proc["extraction"]["ocr"]
            subs = full_proc["extraction"]["subtitles"]
            smerge = full_proc["extraction"]["speech_merge"]
            ch = ext_stats["channels"]
            if asr["segments"]:
                ch["asr_nonempty_count"] += 1
                ext_stats["by_theme"][theme]["asr_nonempty"] += 1
                ext_stats["asr_detected_languages"][asr.get("detected_language") or "unknown"] += 1
            else:
                ext_stats["asr_filtered_reasons"][asr.get("filtered_reason") or "empty"] += 1
            if ocr.get("raw_observations"):
                ch["ocr_raw_nonempty_count"] += 1
            if ocr.get("items"):
                ch["ocr_kept_nonempty_count"] += 1
                ext_stats["by_theme"][theme]["ocr_kept_nonempty"] += 1
            if subs:
                ch["subtitles_nonempty_count"] += 1
                ext_stats["by_theme"][theme]["subtitles_nonempty"] += 1
            if full_proc.get("has_text"):
                ch["full_has_text_count"] += 1
            if proc.get("has_text"):
                ch["asr_scoped_has_text_count"] += 1
            if (full_proc.get("representations") or {}).get("temporal"):
                ch["temporal_representation_nonempty_count"] += 1
            if (full_proc.get("representations") or {}).get("labelled"):
                ch["labelled_representation_nonempty_count"] += 1

            raw_n = int(ocr.get("raw_count") if ocr.get("raw_count") is not None else len(ocr.get("raw_observations") or []))
            kept_n = int(ocr.get("kept_count") if ocr.get("kept_count") is not None else len(ocr.get("items") or []))
            dup_n = int(ocr.get("suppressed_duplicate_count") or 0)
            echo_n = int(ocr.get("suppressed_speech_echo_count") or 0)
            pers_n = int(ocr.get("persistent_overlay_count") or 0)
            ch["total_ocr_raw_observations"] += raw_n
            ch["total_ocr_kept_observations"] += kept_n
            ch["total_ocr_persistent_overlays"] += pers_n
            ch["total_ocr_suppressed_duplicates"] += dup_n
            ch["total_ocr_suppressed_speech_echoes"] += echo_n
            ch["total_ocr_suppressed_low_conf_or_other"] += max(0, raw_n - kept_n - dup_n - echo_n)
            ch["total_asr_segments"] += len(asr.get("segments") or [])
            ch["total_asr_suppressed_overlap"] += int(asr.get("suppressed_overlap_count") or 0)
            ch["total_subtitle_cues"] += len(subs or [])
            ch["total_subtitle_asr_suppressed"] += int(smerge.get("suppressed_asr_count") or 0)

        # Hygiene filtering on ASR-scoped training text (identical to Stage A.2!)
        asr_segs = (proc.get("extraction") or {}).get("asr", {}).get("segments") or []
        if not asr_segs:
            reason = (proc.get("extraction") or {}).get("asr", {}).get("filtered_reason") or proc.get("textless_reason") or "no_asr_speech"
            exclusions.append({"id": eid, "theme": theme, "origin": origin, "reason": "no_asr_speech_or_textless", "detail": reason})
            if is_new:
                ext_stats["by_theme"][theme]["textless_asr"] += 1
            continue

        text = (proc["representations"].get("concat") or "").strip()
        if not text or not proc.get("has_text"):
            reason = proc.get("textless_reason") or "textless_empty"
            exclusions.append({"id": eid, "theme": theme, "origin": origin, "reason": "textless_empty", "detail": reason})
            if is_new:
                ext_stats["by_theme"][theme]["textless_asr"] += 1
            continue

        # Must be genuine Whisper-detected English (not fallback provenance when audio failed!)
        asr_lang = (proc["extraction"]["asr"].get("detected_language") if asr_segs else None)
        lang = asr_lang or proc.get("language")
        if lang != "en":
            exclusions.append({"id": eid, "theme": theme, "origin": origin, "language": lang, "reason": "non_english_detected"})
            if is_new:
                ext_stats["by_theme"][theme]["non_english"] += 1
            continue

        rep3 = trigram_repeat_rate(text)
        if rep3 > MAX_TRIGRAM_REPEAT:
            exclusions.append({"id": eid, "theme": theme, "origin": origin, "trigram_repeat_rate": round(rep3, 4), "reason": "asr_loop_artifact"})
            continue

        raw_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(raw_ids) + 2 > VALIDATED_L4_MAX_TOKENS or len(raw_ids) > context - 2:
            exclusions.append({
                "id": eid, "theme": theme, "origin": origin,
                "raw_tokens": len(raw_ids),
                "reason": "exceeds_l4_validated_4969_context",
            })
            continue

        ex = encode_window(text, tokenizer, context - 2, context)
        sup_tok = ex["supervised_tokens"]
        if sup_tok < MIN_SPOKEN_TOKENS:
            exclusions.append({
                "id": eid, "theme": theme, "origin": origin,
                "supervised_tokens": sup_tok,
                "reason": f"minimal_speech_under_{MIN_SPOKEN_TOKENS}_tokens",
            })
            if is_new:
                ext_stats["by_theme"][theme]["weakly_informative_under_40_tok"] += 1
            continue

        sha1 = rec.get("file_sha1")
        if sha1 and sha1 in seen_sha1s:
            exclusions.append({"id": eid, "theme": theme, "origin": origin, "reason": "exact_media_sha1_duplicate"})
            continue

        norm_hash = hashlib.sha256(normalize_for_match(text).encode()).hexdigest()
        if norm_hash in seen_norm_hashes:
            exclusions.append({
                "id": eid, "theme": theme, "origin": origin,
                "duplicate_of": seen_norm_hashes[norm_hash],
                "reason": "exact_text_duplicate",
            })
            continue

        near_dup_of = None
        for prev_eid, prev_txt in seen_texts.items():
            if token_jaccard(text, prev_txt) >= 0.70:
                near_dup_of = prev_eid
                break
        if near_dup_of is not None:
            exclusions.append({
                "id": eid, "theme": theme, "origin": origin,
                "duplicate_of": near_dup_of,
                "reason": "near_duplicate_text_jaccard_ge_0.70",
            })
            continue

        seen_norm_hashes[norm_hash] = eid
        seen_texts[eid] = text
        if sha1:
            seen_sha1s.add(sha1)

        creator = canonical_creator(rec)
        if is_new:
            ext_stats["by_theme"][theme]["valid_spoken_en"] += 1

        valid_by_theme[theme].append({
            "id": eid,
            "theme": theme,
            "origin": origin,
            "cohort": rec.get("cohort"),
            "pool_origin": rec.get("pool_origin"),
            "segment_role": "stage_b2_append_candidate",
            "subtopic": classify_subtopic(theme, rec.get("title") or ""),
            "source": rec.get("source", "Wikimedia Commons"),
            "source_id": rec.get("source_id"),
            "title": rec.get("title"),
            "page_url": rec.get("page_url"),
            "asset_url": rec.get("asset_url"),
            "file_sha1": sha1,
            "publication_date": rec.get("publication_date"),
            "artist": creator,
            "media_licence": rec.get("media_licence"),
            "media_licence_url": rec.get("media_licence_url"),
            "duration_s": proc["media"].get("duration_s") or rec.get("duration_s"),
            "language": lang,
            "approved_channels": obs.get("approved_channels", ["asr"]),
            "full_observed_channels": full_proc.get("included_channels", []),
            "has_full_multichannel_obs": bool(obs.get("full_processed")),
            "trigram_repeat_rate": round(rep3, 4),
            "sequence_tokens": len(ex["input_ids"]),
            "supervised_tokens": sup_tok,
            "concat_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "private_observation_file": str(obs_path.relative_to(workspace)),
            "private_observation_file_sha256": digest(obs_path),
            "_concat_text": text,
            "_labelled_text": (full_proc.get("representations") or {}).get("labelled"),
            "_temporal_text": (full_proc.get("representations") or {}).get("temporal"),
        })

    # Run ReelGPT's canonical flag_accidental_duplicates over all new Stage B.2 extractions for audit receipt!
    flagged_new = flag_accidental_duplicates(b2_full_records_for_dedup)
    accidental_dups = [
        {"experience_id": r["experience_id"], "duplicate_of": r["accidental_duplicate_of"]}
        for r in flagged_new
        if r.get("accidental_duplicate_of")
    ]
    ext_stats["accidental_duplicates_within_new_b2"] = accidental_dups
    ext_stats["by_theme"] = {k: dict(v) for k, v in ext_stats["by_theme"].items()}
    ext_stats["asr_detected_languages"] = dict(ext_stats["asr_detected_languages"])
    ext_stats["asr_filtered_reasons"] = dict(ext_stats["asr_filtered_reasons"])

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "extraction-report.json", ext_stats)

    # 3. Apply creator cap jointly across immutable prefix + append candidates!
    capped_append: dict[str, list[dict]] = {}
    for theme in ("food", "scitech"):
        prefix_creator_counts = Counter(r["artist"] for r in prefix_by_theme[theme])
        by_creator: dict[str, list[dict]] = {}
        for item in valid_by_theme[theme]:
            by_creator.setdefault(item["artist"], []).append(item)
        kept = []
        for creator, items in sorted(by_creator.items()):
            # Prefer newly full-ingested items and deterministic hash order
            items.sort(key=lambda r: json_digest([SELECTION_SEED, "creator-cap", r["id"]]))
            remaining_slots = max(0, max_per_creator - prefix_creator_counts[creator])
            kept.extend(items[:remaining_slots])
            for dropped in items[remaining_slots:]:
                exclusions.append({
                    "id": dropped["id"],
                    "theme": theme,
                    "origin": dropped["origin"],
                    "artist": creator,
                    "supervised_tokens": dropped["supervised_tokens"],
                    "reason": f"creator_cap_max_{max_per_creator}_including_prefix",
                })
        capped_append[theme] = kept

    avail_food = 32 + len(capped_append["food"])
    avail_sci = 32 + len(capped_append["scitech"])
    min_avail = min(avail_food, avail_sci)
    print(
        f"Available valid spoken-EN (including 32 prefix, creator cap <= {max_per_creator}): "
        f"Food={avail_food} (32+{len(capped_append['food'])}), "
        f"SciTech={avail_sci} (32+{len(capped_append['scitech'])})"
    )

    if min_avail < MIN_FLOOR_N:
        shortfall = {
            "status": "STOP_SHORTFALL_BELOW_N52_FLOOR",
            "min_floor_n": MIN_FLOOR_N,
            "available_food_total": avail_food,
            "available_scitech_total": avail_sci,
            "exclusion_counts": dict(Counter(e["reason"] for e in exclusions)),
            "exclusions": exclusions,
        }
        write_json(output_dir / "selection.json", shortfall)
        raise RuntimeError(
            f"STOP GATE TRIGGERED: min_avail={min_avail} < N={MIN_FLOOR_N} "
            f"(Food={avail_food}, SciTech={avail_sci}). Report shortfall without relaxing eligibility!"
        )

    # 4. Evaluate candidate N values (N=80 stretch, N=64 primary, plus fallback even Ns >= 52)
    def evaluate_n(total_n: int) -> dict | None:
        append_k = total_n - 32
        if append_k <= 0 or append_k % 2 != 0 or append_k > len(capped_append["food"]) or append_k > len(capped_append["scitech"]):
            return None
        pairs, log_l1 = optimal_length_match_seeded(capped_append["food"], capped_append["scitech"], append_k)
        app_f, app_s = order_appended_pairs(pairs)
        full_f = prefix_by_theme["food"] + app_f
        full_s = prefix_by_theme["scitech"] + app_s
        mid = 32 + append_k // 2
        cps = [32, mid, total_n]
        f_toks = [r["supervised_tokens"] for r in full_f]
        s_toks = [r["supervised_tokens"] for r in full_s]
        cp_spreads = {}
        max_spread = 0.0
        for cp in cps:
            tf, ts = sum(f_toks[:cp]), sum(s_toks[:cp])
            sp = abs(tf - ts) / ((tf + ts) / 2.0) * 100.0
            cp_spreads[str(cp)] = {"food_tokens": tf, "scitech_tokens": ts, "diff_tokens": tf - ts, "rel_diff_pct": round(sp, 3)}
            max_spread = max(max_spread, sp)
        ks_append = ks_statistic([r["supervised_tokens"] for r in app_f], [r["supervised_tokens"] for r in app_s])
        ks_total = ks_statistic(f_toks, s_toks)
        uc_f = len({r["artist"] for r in full_f})
        uc_s = len({r["artist"] for r in full_s})
        min_creators_req = 44 if total_n >= 80 else 36
        passes = (max_spread <= 3.0 and ks_append < 0.15 and uc_f >= min_creators_req and uc_s >= min_creators_req)
        return {
            "total_n": total_n,
            "append_k": append_k,
            "checkpoints": cps,
            "cp_parity": cp_spreads,
            "max_cp_spread_pct": round(max_spread, 3),
            "ks_append": round(ks_append, 4),
            "ks_total": round(ks_total, 4),
            "log_l1_sum": log_l1,
            "unique_creators_food": uc_f,
            "unique_creators_scitech": uc_s,
            "min_creators_required": min_creators_req,
            "passes_protocol_gates": passes,
            "_pairs": pairs,
            "_full_f": full_f,
            "_full_s": full_s,
        }

    feasibility_candidates = [STRETCH_TARGET_N, PRIMARY_TARGET_N]
    if target_n is not None and target_n not in feasibility_candidates:
        feasibility_candidates.insert(0, target_n)
    max_even = (min_avail // 2) * 2
    if max_even < PRIMARY_TARGET_N and max_even not in feasibility_candidates:
        feasibility_candidates.append(max_even)

    diag_evals = {}
    for cand_n in feasibility_candidates:
        res = evaluate_n(cand_n)
        if res is not None:
            diag_evals[cand_n] = res

    if target_n is not None:
        if target_n not in diag_evals:
            raise ValueError(f"Requested target_n={target_n} is not feasible (min_avail={min_avail})")
        chosen = diag_evals[target_n]
    elif STRETCH_TARGET_N in diag_evals and diag_evals[STRETCH_TARGET_N]["passes_protocol_gates"]:
        chosen = diag_evals[STRETCH_TARGET_N]
    elif PRIMARY_TARGET_N in diag_evals and diag_evals[PRIMARY_TARGET_N]["passes_protocol_gates"]:
        chosen = diag_evals[PRIMARY_TARGET_N]
    elif PRIMARY_TARGET_N in diag_evals:
        chosen = diag_evals[PRIMARY_TARGET_N]
    else:
        chosen = diag_evals[max(diag_evals)]

    chosen_n = chosen["total_n"]
    checkpoints = chosen["checkpoints"]
    full_food = chosen["_full_f"]
    full_sci = chosen["_full_s"]
    chosen_pairs = chosen["_pairs"]

    selected_ids = {r["id"] for r in full_food} | {r["id"] for r in full_sci}
    for theme, pool in (("food", capped_append["food"]), ("scitech", capped_append["scitech"])):
        for item in pool:
            if item["id"] not in selected_ids:
                exclusions.append({
                    "id": item["id"],
                    "theme": theme,
                    "origin": item["origin"],
                    "artist": item["artist"],
                    "supervised_tokens": item["supervised_tokens"],
                    "reason": "unselected_by_optimal_length_matching_cap",
                })

    # 5. Write private representations (STRICTLY in .local/open-video/)
    unique_selected = sorted({r["id"]: r for r in (*full_food, *full_sci)}.values(), key=lambda r: r["id"])
    private_reps = [
        {
            "id": r["id"],
            "theme": r["theme"],
            "segment_role": r["segment_role"],
            "concat_sha256": r["concat_sha256"],
            "supervised_tokens": r["supervised_tokens"],
            "concat": r["_concat_text"],
            "labelled": r.get("_labelled_text"),
            "temporal": r.get("_temporal_text"),
        }
        for r in unique_selected
    ]
    reps_path = workspace / "stage-b2-representations.json"
    write_json(reps_path, private_reps)
    reps_sha = digest(reps_path)

    # 6. Compute final full-stream token digests (and re-verify prefix digests on the final assembled lists!)
    def stream_meta(label: str, recs: list[dict], expected_pref_sha: str) -> dict:
        out_recs = []
        cum = 0
        all_exs = []
        for idx, r in enumerate(recs, 1):
            ex = encode_window(r["_concat_text"], tokenizer, context - 2, context)
            all_exs.append(ex)
            cum += r["supervised_tokens"]
            row = {k: v for k, v in r.items() if not k.startswith("_")}
            row["exposure_index"] = idx
            row["cumulative_supervised_tokens"] = cum
            row["tokens_sha256"] = json_digest(ex)
            out_recs.append(row)

        pref_sha = json_digest(all_exs[:32])
        if pref_sha != expected_pref_sha:
            raise ValueError(f"Post-assembly prefix SHA256 mismatch for {label}: {pref_sha} != {expected_pref_sha}")

        toks = [r["supervised_tokens"] for r in out_recs]
        seqs = [r["sequence_tokens"] for r in out_recs]
        app_toks = toks[32:]
        return {
            "label": label,
            "total_experiences": len(out_recs),
            "prefix_experiences": 32,
            "appended_experiences": len(out_recs) - 32,
            "prefix_tokens_sha256": pref_sha,
            "stream_tokens_sha256": json_digest(all_exs),
            "unique_creators": len({r["artist"] for r in out_recs}),
            "top_creators": Counter(r["artist"] for r in out_recs).most_common(10),
            "origin_counts": dict(Counter(r.get("origin", "stage_a2_prefix") for r in out_recs)),
            "subtopic_counts": dict(Counter(r["subtopic"] for r in out_recs)),
            "language_counts": dict(Counter(r["language"] for r in out_recs)),
            "licence_counts": dict(Counter(r["media_licence"] for r in out_recs)),
            "duration_s_median": round(median(r["duration_s"] for r in out_recs if r["duration_s"]), 1),
            "duration_s_mean": round(mean(r["duration_s"] for r in out_recs if r["duration_s"]), 1),
            "checkpoint_supervised_tokens": {str(cp): sum(toks[:cp]) for cp in checkpoints},
            "token_distribution": token_stats(toks),
            "append_token_distribution": token_stats(app_toks),
            "sequence_token_distribution": token_stats(seqs),
            "max_sequence_tokens": max(seqs),
            "exposure_order": [r["id"] for r in out_recs],
            "records": out_recs,
        }

    arms_meta = {
        "food": stream_meta("food_cooking", full_food, EXPECTED_PREFIX_FOOD_SHA256),
        "scitech": stream_meta("science_tech", full_sci, EXPECTED_PREFIX_SCITECH_SHA256),
    }

    pair_abs_diffs = [abs(a["supervised_tokens"] - b["supervised_tokens"]) for a, b in chosen_pairs]
    feasibility_table = {
        str(k): {fk: fv for fk, fv in v.items() if not fk.startswith("_")}
        for k, v in sorted(diag_evals.items())
    }
    matching_report = {
        "experiment": "gemma-open-video-stage-b2",
        "selection_seed": SELECTION_SEED,
        "locked_n": chosen_n,
        "checkpoints": checkpoints,
        "checkpoints_token_parity": chosen["cp_parity"],
        "sequence_length_ks": {
            "append_food_vs_scitech": chosen["ks_append"],
            "total_food_vs_scitech": chosen["ks_total"],
        },
        "paired_append_token_diff": {
            "median_abs_diff": float(median(pair_abs_diffs)),
            "mean_abs_diff": round(mean(pair_abs_diffs), 2),
            "max_abs_diff": max(pair_abs_diffs),
        },
        "language_parity": {t: arms_meta[t]["language_counts"] for t in ("food", "scitech")},
        "creator_diversity": {t: arms_meta[t]["unique_creators"] for t in ("food", "scitech")},
        "duration_s_median": {t: arms_meta[t]["duration_s_median"] for t in ("food", "scitech")},
        "duration_s_mean": {t: arms_meta[t]["duration_s_mean"] for t in ("food", "scitech")},
        "subtopic_distributions": {t: arms_meta[t]["subtopic_counts"] for t in ("food", "scitech")},
        "licence_distributions": {t: arms_meta[t]["licence_counts"] for t in ("food", "scitech")},
        "feasibility_by_n": feasibility_table,
    }

    selection_doc = {
        "experiment": "gemma-open-video-stage-b2",
        "selection_seed": SELECTION_SEED,
        "min_spoken_tokens": MIN_SPOKEN_TOKENS,
        "max_trigram_repeat": MAX_TRIGRAM_REPEAT,
        "max_per_creator": max_per_creator,
        "min_floor_n": MIN_FLOOR_N,
        "primary_target_n": PRIMARY_TARGET_N,
        "stretch_target_n": STRETCH_TARGET_N,
        "prefix_count_per_theme": 32,
        "raw_append_eligible_counts": {
            "food": sum(1 for _, t, _ in raw_append_candidates if t == "food"),
            "scitech": sum(1 for _, t, _ in raw_append_candidates if t == "scitech"),
        },
        "valid_append_after_hygiene_before_creator_cap": {
            "food": len(valid_by_theme["food"]),
            "scitech": len(valid_by_theme["scitech"]),
        },
        "valid_total_after_creator_cap": {
            "food": avail_food,
            "scitech": avail_sci,
        },
        "locked_n_per_theme": chosen_n,
        "feasible_n64": PRIMARY_TARGET_N in diag_evals and diag_evals[PRIMARY_TARGET_N]["passes_protocol_gates"],
        "feasible_n80": STRETCH_TARGET_N in diag_evals and diag_evals[STRETCH_TARGET_N]["passes_protocol_gates"],
        "unique_selected_experiences": len(unique_selected),
        "exclusion_counts": dict(Counter(e["reason"] for e in exclusions)),
        "exclusions": exclusions,
    }

    write_json(output_dir / "selection.json", selection_doc)
    write_json(output_dir / "matching-report.json", matching_report)

    corpus_doc = {
        "experiment": "gemma-open-video-stage-b2",
        "phase": "phase1_cpu_corpus_ready_phase2_unauthorised",
        "selection_seed": SELECTION_SEED,
        "selection_sha256": digest(output_dir / "selection.json"),
        "matching_report_sha256": digest(output_dir / "matching-report.json"),
        "extraction_report_sha256": digest(output_dir / "extraction-report.json"),
        "rights_audit_sha256": digest(output_dir / "rights-audit.json"),
        "private_representations_sha256": reps_sha,
        "representation": "concat",
        "training_channel_policy": "asr_scoped_for_stage_a2_prefix_continuity_with_full_multichannel_observations_preserved",
        "experiences_per_theme": chosen_n,
        "unique_experiences_total": len(unique_selected),
        "checkpoints": checkpoints,
        "prefix_verification": {
            "stage_a2_corpus_sha256": digest(STAGE_A2_DIR / "corpus.json"),
            "food_prefix_32_tokens": EXPECTED_PREFIX_FOOD_TOKENS,
            "food_prefix_32_tokens_sha256": EXPECTED_PREFIX_FOOD_SHA256,
            "food_prefix_verified_exact": True,
            "scitech_prefix_32_tokens": EXPECTED_PREFIX_SCITECH_TOKENS,
            "scitech_prefix_32_tokens_sha256": EXPECTED_PREFIX_SCITECH_SHA256,
            "scitech_prefix_verified_exact": True,
        },
        "themes": arms_meta,
    }
    write_json(output_dir / "corpus.json", corpus_doc)

    print(
        f"Assembled Stage B.2 corpus: N={chosen_n}/theme (checkpoints={checkpoints}) | "
        f"Food={arms_meta['food']['checkpoint_supervised_tokens'][str(chosen_n)]} tok ({arms_meta['food']['unique_creators']} creators) | "
        f"SciTech={arms_meta['scitech']['checkpoint_supervised_tokens'][str(chosen_n)]} tok ({arms_meta['scitech']['unique_creators']} creators) | "
        f"max_spread={chosen['max_cp_spread_pct']}% | ks_append={chosen['ks_append']}"
    )
    return corpus_doc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(".local/open-video"))
    parser.add_argument("--model-dir", type=Path, default=Path(".local/gemma-g0-metadata"))
    parser.add_argument("--output-dir", type=Path, default=STAGE_B2_DIR)
    parser.add_argument("--target-n", type=int, default=None)
    parser.add_argument("--max-per-creator", type=int, default=MAX_PER_CREATOR)
    args = parser.parse_args()
    assemble_stage_b2(
        args.workspace,
        args.model_dir,
        args.output_dir,
        target_n=args.target_n,
        max_per_creator=args.max_per_creator,
    )


if __name__ == "__main__":
    main()
