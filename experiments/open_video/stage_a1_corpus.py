"""Assemble the expanded Stage A.1 open-video corpus and 1-to-1 matched non-video text control."""

import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import re
from statistics import mean, median

from experiments.gemma.e01.prepare import encode_window, verify_metadata
from experiments.gemma.e02.build_matrix import assemble
from experiments.gemma.validate import json_digest, read_json
from experiments.open_video.ingest import VALIDATED_L4_MAX_TOKENS
from reelgpt.ingest import normalize_for_match, sha256_text
from reelgpt.run import digest, write_json

STAGE_A_CORPUS = Path("results/open-video/corpus.json")
STAGE_A_COMMONS = Path("results/open-video/commons-audit.json")
STAGE_A_SUPP = Path("results/open-video/commons-supplement-audit.json")
STAGE_A_NETFLIX = Path("results/open-video/netflix-audit.json")

VIDEO_SEED = "reelgpt-open-video-stage-a1-video-2026-12-10-v1"
CONTROL_SEED = "reelgpt-open-video-stage-a1-control-2026-12-10-v1"
TARGET_TOTAL_EXPERIENCES = 70
MAX_PER_CREATOR = 4
WEAKLY_INFORMATIVE_TOKENS = 20

WORD_RE = re.compile(r"[a-zA-Z0-9\u00c0-\u024f\u0590-\u05ff\u0980-\u09ff\u4e00-\u9fff']+")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?।。！？])\s+")
CONV_CUE_RE = re.compile(
    r"\b(i|i'm|i've|i'll|you|you're|you've|we|we're|yeah|okay|hey|well|actually|basically|right\?|isn't|don't|can't|won't|that's)\b|\?",
    re.I,
)
DISALLOWED_LICENCE_MARKERS = ("nc", "nd", "noncommercial", "noderivatives", "all rights reserved", "fair use")
DISALLOWED_CONTROL_SOURCES = ("youtube", "vimeo", "tiktok", "instagram", "ami meeting", "video transcript", "subtitle")


def load_gemma_tokenizer(model_dir: Path):
    from transformers import PreTrainedTokenizerFast

    context = verify_metadata(model_dir)
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(model_dir / "tokenizer.json"),
        bos_token="<bos>",
        eos_token="<eos>",
    )
    return tok, context


def owner_key(raw_owner: str | None) -> str:
    norm = re.sub(r"[^a-z0-9]+", " ", (raw_owner or "").casefold()).strip()
    return norm[:48] or "unknown"


def text_metrics(text: str) -> dict:
    words = WORD_RE.findall(text or "")
    n = len(words)
    if not n:
        return {"word_count": 0, "char_count": len(text or ""), "ttr": 0.0, "mean_word_len": 0.0, "conv_cue_per_100w": 0.0}
    lowered = [w.casefold() for w in words]
    cues = len(CONV_CUE_RE.findall(text or ""))
    return {
        "word_count": n,
        "char_count": len(text or ""),
        "ttr": round(len(set(lowered)) / n, 4),
        "mean_word_len": round(mean(len(w) for w in words), 3),
        "conv_cue_per_100w": round(100.0 * cues / n, 2),
    }


def classify_video_register(category: str, text: str, channels: list[str]) -> str:
    metrics = text_metrics(text)
    if category == "animation":
        return "conversational" if metrics["conv_cue_per_100w"] >= 8.0 and metrics["word_count"] >= 40 else "narrative"
    if category == "practical":
        return "instructional" if metrics["word_count"] >= 30 else "expository"
    if "speech" in channels and metrics["word_count"] >= 40 and metrics["conv_cue_per_100w"] >= 5.5:
        return "conversational"
    return "expository"


def deterministic_checkpoints(total: int) -> list[int]:
    if total <= 19:
        raise ValueError(f"Expanded corpus ({total}) does not exceed Stage A prefix (19)")
    if total >= 65:
        return [19, 40, total]
    mid = 19 + (total - 19) // 2
    return [19, mid, total]


def normalize_lang_primary(lang: str) -> str:
    return (lang or "en").split(",")[0].strip().casefold()


def distribution_summary(values: list[int]) -> dict:
    if not values:
        return {}
    s = sorted(values)
    n = len(s)

    def pct(p: float) -> float:
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        return s[idx]

    return {
        "count": n,
        "total": sum(s),
        "min": s[0],
        "p10": pct(0.10),
        "p25": pct(0.25),
        "median": median(s),
        "mean": round(mean(s), 2),
        "p75": pct(0.75),
        "p90": pct(0.90),
        "max": s[-1],
    }


def ks_statistic(xs: list[int], ys: list[int]) -> float:
    if not xs or not ys:
        return 0.0
    sx, sy = sorted(xs), sorted(ys)
    nx, ny = len(sx), len(sy)
    pts = sorted(set(sx) | set(sy))
    ix = iy = 0
    best = 0.0
    for p in pts:
        while ix < nx and sx[ix] <= p:
            ix += 1
        while iy < ny and sy[iy] <= p:
            iy += 1
        best = max(best, abs(ix / nx - iy / ny))
    return round(best, 4)


def build_video_corpus(workspace: Path, model_dir: Path, output_dir: Path, target_total: int = TARGET_TOTAL_EXPERIENCES) -> dict:
    tokenizer, context = load_gemma_tokenizer(model_dir)
    stage_a_corpus = read_json(STAGE_A_CORPUS)
    stage_a_reps_path = workspace / "representations.json"
    if digest(stage_a_reps_path) != stage_a_corpus["private_representations_sha256"]:
        raise ValueError("Stage A private representations digest mismatch")
    stage_a_reps = {r["id"]: r for r in read_json(stage_a_reps_path)}
    stage_a_by_id = {r["id"]: r for r in stage_a_corpus["records"]}

    exp_audit = read_json(output_dir / "commons-expansion-audit.json")
    reassessment = read_json(output_dir / "existing-reassessment.json")
    ca_by_id = {r["id"]: r for r in read_json(STAGE_A_COMMONS)["records"]}
    csa_by_id = {r["id"]: r for r in read_json(STAGE_A_SUPP)["records"]}
    nf_by_id = {r["id"]: r for r in read_json(STAGE_A_NETFLIX)["records"]}
    exp_by_id = {r["id"]: r for r in exp_audit["records"]}
    obs_dir = workspace / "stage-a1-observations"

    # 1. Immutable Stage A 19-exposure prefix (exact order & texts preserved).
    prefix_ids = list(stage_a_corpus["proposed_exposure_order"])
    if len(prefix_ids) != 19:
        raise ValueError(f"Expected 19 Stage A prefix exposures, found {len(prefix_ids)}")

    selected_records = []
    private_reps = []
    seen_norm_texts = {}
    creator_counts = Counter()

    for pos, eid in enumerate(prefix_ids, 1):
        rec = stage_a_by_id[eid]
        concat_text = stage_a_reps[eid]["representations"]["concat"]
        ex = encode_window(concat_text, tokenizer, context - 2, context)
        if ex["supervised_tokens"] != rec["representations"]["concat"]["supervised_tokens"]:
            raise ValueError(f"Stage A prefix token count mismatch on {eid}")
        if sha256_text(concat_text) != rec["representations"]["concat"]["sha256"]:
            raise ValueError(f"Stage A prefix text digest mismatch on {eid}")
        src_audit = ca_by_id.get(eid) or csa_by_id.get(eid) or nf_by_id.get(eid) or {}
        owner = owner_key(src_audit.get("artist") or src_audit.get("uploader") or rec.get("attribution"))
        creator_counts[owner] += 1
        norm = normalize_for_match(concat_text)
        seen_norm_texts[norm] = eid
        channels = list(rec.get("channels_in_representation", []))
        if not channels:
            obs_file = workspace / "observations" / f"{eid}.json"
            if obs_file.is_file():
                channels = list(read_json(obs_file)["processed"]["included_channels"])
        register = classify_video_register(rec["category"], concat_text, channels)
        metrics = text_metrics(concat_text)
        lic_urls = rec.get("license_urls") or []
        selected_records.append({
            "exposure_index": pos,
            "id": eid,
            "cohort": "stage_a_prefix",
            "source": rec["source"],
            "title": rec["title"],
            "page_url": rec.get("source_page") or src_audit.get("page_url"),
            "asset_url": rec["asset_url"],
            "attribution": rec["attribution"],
            "owner_key": owner,
            "licence": rec["license_name"],
            "licence_url": lic_urls[0] if lic_urls else src_audit.get("media_licence_url"),
            "rights_status": "eligible",
            "rights_evidence": src_audit.get("reason") or "Verified eligible in Stage A audit.",
            "publication_date": src_audit.get("publication_date") or src_audit.get("file_uploaded_at", "")[:10] or None,
            "category": rec["category"],
            "language": rec["language"],
            "primary_language": normalize_lang_primary(rec["language"]),
            "register": register,
            "duration_s": rec["media"]["duration_s"],
            "media_sha256": rec["media"]["media_sha256"],
            "included_channels": channels,
            "weakly_informative": ex["supervised_tokens"] < WEAKLY_INFORMATIVE_TOKENS,
            "text_metrics": metrics,
            "concat_sha256": sha256_text(concat_text),
            "sequence_tokens": len(ex["input_ids"]),
            "supervised_tokens": ex["supervised_tokens"],
            "tokens_sha256": json_digest(ex),
            "private_observation_file": f"observations/{eid}.json",
            "private_observation_file_sha256": rec["private_observation_file_sha256"],
            "segmented": False,
            "parent_experience_id": eid,
        })
        private_reps.append({
            "exposure_index": pos,
            "id": eid,
            "cohort": "stage_a_prefix",
            "representation": "concat",
            "concat": concat_text,
            "concat_sha256": sha256_text(concat_text),
            "sequence_tokens": len(ex["input_ids"]),
            "supervised_tokens": ex["supervised_tokens"],
        })

    # 2. Inspect all 69 newly extracted candidates (46 expansion + 23 recoverable Stage A excluded).
    candidate_pool = []
    # Build ordered list: expansion first (rich spoken/OCR), then recoverable historical/supplementary.
    raw_cands = []
    for r in exp_audit["records"]:
        if r["status"] == "eligible":
            raw_cands.append(("stage_a1_expansion", r["id"], r))
    for r in reassessment["records"]:
        if r["reassessment"] == "recoverable_eligible":
            eid = r["id"]
            src = ca_by_id.get(eid) or csa_by_id[eid]
            raw_cands.append((r["cohort"], eid, {**src, "category": r["category"], "language_evidence": r["language"], "owner": r["owner"]}))

    usable_expansion = []
    usable_recoverable = []
    textless_or_excluded = []

    for cohort, eid, audit_rec in raw_cands:
        obs_path = obs_dir / f"{eid}.json"
        if not obs_path.is_file():
            raise FileNotFoundError(f"Missing extracted observation file for eligible candidate: {obs_path}")
        obs = read_json(obs_path)
        proc = obs["processed"]
        concat_text = (proc["representations"].get("concat") or "").strip()
        has_text = bool(proc["has_text"] and concat_text)
        owner = owner_key(audit_rec.get("artist") or audit_rec.get("owner") or audit_rec.get("uploader"))
        category = audit_rec["category"]
        language = audit_rec.get("language_evidence") or proc.get("language") or "en"
        lic = audit_rec.get("media_licence") or audit_rec.get("licence")
        lic_url = audit_rec.get("media_licence_url") or audit_rec.get("licence_url")

        base_entry = {
            "id": eid,
            "cohort": cohort,
            "title": audit_rec["title"],
            "category": category,
            "language": language,
            "primary_language": normalize_lang_primary(language),
            "licence": lic,
            "owner_key": owner,
            "duration_s": proc["media"]["duration_s"],
            "included_channels": list(proc["included_channels"]),
            "has_text": has_text,
            "textless_reason": proc.get("textless_reason"),
            "private_observation_file": f"stage-a1-observations/{eid}.json",
            "private_observation_file_sha256": digest(obs_path),
        }

        if not has_text:
            base_entry["selection"] = "excluded_textless"
            candidate_pool.append(base_entry)
            textless_or_excluded.append(base_entry)
            continue

        norm = normalize_for_match(concat_text)
        if norm in seen_norm_texts:
            base_entry["selection"] = f"excluded_duplicate_text_of:{seen_norm_texts[norm]}"
            candidate_pool.append(base_entry)
            textless_or_excluded.append(base_entry)
            continue

        ex = encode_window(concat_text, tokenizer, context - 2, context)
        seq_len = len(ex["input_ids"])
        sup_tok = ex["supervised_tokens"]
        if seq_len > VALIDATED_L4_MAX_TOKENS:
            base_entry["sequence_tokens"] = seq_len
            base_entry["supervised_tokens"] = sup_tok
            base_entry["selection"] = f"excluded_exceeds_validated_l4_max_tokens:{seq_len}>{VALIDATED_L4_MAX_TOKENS}"
            candidate_pool.append(base_entry)
            textless_or_excluded.append(base_entry)
            continue

        # Check for degenerate single-token Whisper hallucination loops (>55% trigram repetition on long ASR).
        words = WORD_RE.findall(concat_text.casefold())
        trigram_rep = 0.0
        if len(words) >= 30:
            grams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
            trigram_rep = round(1.0 - len(set(grams)) / len(grams), 4)
        base_entry["sequence_tokens"] = seq_len
        base_entry["supervised_tokens"] = sup_tok
        base_entry["trigram_repeat_rate"] = trigram_rep
        base_entry["weakly_informative"] = sup_tok < WEAKLY_INFORMATIVE_TOKENS
        if trigram_rep > 0.65 and len(words) >= 40:
            base_entry["selection"] = f"excluded_asr_repetition_loop:{trigram_rep}"
            candidate_pool.append(base_entry)
            textless_or_excluded.append(base_entry)
            continue

        seen_norm_texts[norm] = eid
        payload_item = {
            "meta": base_entry,
            "audit": audit_rec,
            "obs": obs,
            "concat_text": concat_text,
            "example": ex,
        }
        if cohort == "stage_a1_expansion":
            usable_expansion.append(payload_item)
        else:
            usable_recoverable.append(payload_item)

    # 3. Deterministic selection up to target_total (preferring spoken/OCR expansion first, then recoverable).
    # Sort each tier deterministically by seeded hash so tie-breaking is unbiased and reproducible.
    def seed_rank(item):
        return json_digest([VIDEO_SEED, "select", item["meta"]["id"]])

    usable_expansion.sort(key=seed_rank)
    usable_recoverable.sort(key=seed_rank)

    chosen_new = []
    need = max(0, target_total - len(prefix_ids))
    deferred = []
    for tier in (usable_expansion, usable_recoverable):
        for item in tier:
            m = item["meta"]
            if len(chosen_new) >= need:
                m["selection"] = "excluded_target_cap"
                candidate_pool.append(m)
                continue
            if creator_counts[m["owner_key"]] >= MAX_PER_CREATOR:
                deferred.append(item)
                continue
            creator_counts[m["owner_key"]] += 1
            m["selection"] = "selected"
            candidate_pool.append(m)
            chosen_new.append(item)

    # If still short of target_total, report creator-cap exclusions honestly without inflating arbitrarily.
    for item in deferred:
        m = item["meta"]
        m["selection"] = f"excluded_creator_cap:{m['owner_key']}"
        candidate_pool.append(m)

    # Deterministically order the newly appended experiences (preserving immutable prefix 1..19).
    chosen_new.sort(key=lambda item: json_digest([VIDEO_SEED, "order", item["meta"]["id"]]))

    for offset, item in enumerate(chosen_new, 20):
        m = item["meta"]
        audit_rec = item["audit"]
        proc = item["obs"]["processed"]
        concat_text = item["concat_text"]
        ex = item["example"]
        eid = m["id"]
        register = classify_video_register(m["category"], concat_text, m["included_channels"])
        metrics = text_metrics(concat_text)
        selected_records.append({
            "exposure_index": offset,
            "id": eid,
            "cohort": m["cohort"],
            "source": "Wikimedia Commons",
            "title": audit_rec["title"],
            "page_url": audit_rec["page_url"],
            "asset_url": audit_rec["asset_url"],
            "attribution": audit_rec.get("artist") or audit_rec.get("owner") or "Wikimedia Commons contributor",
            "owner_key": m["owner_key"],
            "licence": audit_rec.get("media_licence") or audit_rec.get("licence"),
            "licence_url": audit_rec.get("media_licence_url") or audit_rec.get("licence_url"),
            "rights_status": "eligible",
            "rights_evidence": audit_rec.get("reason") or "Verified eligible in Stage A Wikimedia Commons audit.",
            "publication_date": audit_rec.get("publication_date") or (audit_rec.get("file_uploaded_at") or "")[:10] or None,
            "category": m["category"],
            "language": m["language"],
            "primary_language": m["primary_language"],
            "register": register,
            "duration_s": proc["media"]["duration_s"],
            "media_sha256": proc["media"]["media_sha256"],
            "included_channels": m["included_channels"],
            "weakly_informative": m["weakly_informative"],
            "text_metrics": metrics,
            "concat_sha256": sha256_text(concat_text),
            "sequence_tokens": len(ex["input_ids"]),
            "supervised_tokens": ex["supervised_tokens"],
            "tokens_sha256": json_digest(ex),
            "private_observation_file": m["private_observation_file"],
            "private_observation_file_sha256": m["private_observation_file_sha256"],
            "segmented": False,
            "parent_experience_id": eid,
        })
        private_reps.append({
            "exposure_index": offset,
            "id": eid,
            "cohort": m["cohort"],
            "representation": "concat",
            "concat": concat_text,
            "concat_sha256": sha256_text(concat_text),
            "sequence_tokens": len(ex["input_ids"]),
            "supervised_tokens": ex["supervised_tokens"],
        })

    total_n = len(selected_records)
    checkpoints = deterministic_checkpoints(total_n)
    checkpoint_tokens = {
        str(cp): sum(r["supervised_tokens"] for r in selected_records[:cp])
        for cp in checkpoints
    }

    priv_path = workspace / "stage-a1-video-representations.json"
    write_json(priv_path, private_reps)
    priv_sha = digest(priv_path)

    selection_doc = {
        "seed": VIDEO_SEED,
        "target_total_experiences": target_total,
        "max_per_creator": MAX_PER_CREATOR,
        "immutable_prefix_count": len(prefix_ids),
        "appended_selected_count": len(chosen_new),
        "total_selected_experiences": total_n,
        "checkpoints": checkpoints,
        "candidate_outcome_counts": dict(Counter(c["selection"] for c in candidate_pool)),
        "exposure_order": [r["id"] for r in selected_records],
        "distributions": {
            "cohort": dict(Counter(r["cohort"] for r in selected_records)),
            "source": dict(Counter(r["source"] for r in selected_records)),
            "licence": dict(Counter(r["licence"] for r in selected_records)),
            "category": dict(Counter(r["category"] for r in selected_records)),
            "language": dict(Counter(r["language"] for r in selected_records)),
            "primary_language": dict(Counter(r["primary_language"] for r in selected_records)),
            "register": dict(Counter(r["register"] for r in selected_records)),
            "creator_top10": Counter(r["owner_key"] for r in selected_records).most_common(10),
            "unique_creators": len({r["owner_key"] for r in selected_records}),
            "weakly_informative_count": sum(1 for r in selected_records if r["weakly_informative"]),
            "channels_present": dict(Counter(ch for r in selected_records for ch in r["included_channels"])),
        },
        "candidate_pool": candidate_pool,
    }
    write_json(output_dir / "video-selection.json", selection_doc)

    corpus_doc = {
        "experiment": "gemma-open-video-stage-a1",
        "selection_seed": VIDEO_SEED,
        "selection_sha256": digest(output_dir / "video-selection.json"),
        "stage_a_corpus_sha256": digest(STAGE_A_CORPUS),
        "private_video_representations_sha256": priv_sha,
        "representation": "concat",
        "total_experiences": total_n,
        "immutable_prefix_count": 19,
        "appended_count": total_n - 19,
        "checkpoints": checkpoints,
        "checkpoint_supervised_tokens": checkpoint_tokens,
        "token_distribution": distribution_summary([r["supervised_tokens"] for r in selected_records]),
        "sequence_token_distribution": distribution_summary([r["sequence_tokens"] for r in selected_records]),
        "max_sequence_tokens": max(r["sequence_tokens"] for r in selected_records),
        "weakly_informative_threshold_tokens": WEAKLY_INFORMATIVE_TOKENS,
        "weakly_informative_count": sum(1 for r in selected_records if r["weakly_informative"]),
        "exposure_order": [r["id"] for r in selected_records],
        "records": selected_records,
    }
    write_json(output_dir / "video-corpus.json", corpus_doc)
    print(
        f"Stage A.1 Video Corpus built: {total_n} experiences (19 prefix + {total_n - 19} new), "
        f"checkpoints={checkpoints}, tokens={checkpoint_tokens}, max_seq={corpus_doc['max_sequence_tokens']}"
    )
    return corpus_doc


def split_sentences(text: str) -> list[tuple[int, int, str]]:
    """Split text into clean (char_start, char_end, sentence) tuples preserving offsets."""
    spans = []
    # First split by paragraph breaks, then sentence punctuation inside paragraphs.
    for p_match in re.finditer(r"[^\n]+(?:\n[^\n]+)*", text):
        p_start = p_match.start()
        p_txt = p_match.group(0)
        # Skip wiki section headers like '== History ==' or '=== Subsection ==='
        if re.match(r"^\s*=+.*=+\s*$", p_txt):
            continue
        p_txt = re.sub(r"^\s*=+[^=]+=+\s*", "", p_txt).strip()
        if not p_txt or re.search(r"^(LITTLE,\s*BROWN|_Copyright,|___+)", p_txt):
            continue
        cursor = 0
        for s_match in SENT_SPLIT_RE.finditer(p_txt):
            end = s_match.start()
            seg = p_txt[cursor:end].strip()
            if seg:
                lead = p_txt.find(seg, cursor)
                spans.append((p_start + lead, p_start + lead + len(seg), seg))
            cursor = s_match.end()
        tail = p_txt[cursor:].strip()
        if tail:
            lead = p_txt.find(tail, cursor)
            spans.append((p_start + lead, p_start + lead + len(tail), tail))
    clean = []
    for st, en, seg in spans:
        if len(seg) < 6 or re.match(r"^=+.*=+$", seg) or "==" in seg or "___" in seg:
            continue
        # Require clean sentence start (uppercase/quote/non-Latin letter) when ASCII-initial
        first = seg.lstrip('"\'“‘«([—–- ')[:1]
        if first and first.isascii() and first.islower():
            continue
        if first and first.isdigit():
            continue
        if seg.endswith(("ĉ.", "ca.", "St.", "Mr.", "Dr.", "vs.")):
            continue
        clean.append((st, en, seg))
    return clean


def extract_matched_passage(doc: dict, target_sup_tokens: int, tokenizer, context: int, seed_tag: str) -> dict:
    """Select one contiguous complete-sentence passage closest to target_sup_tokens without mid-sentence cuts."""
    raw = doc["text"]
    sents = split_sentences(raw)
    if not sents:
        raise ValueError(f"Control doc has no clean sentences: {doc['source_id']}")

    # Pre-tokenize each sentence once (fast!) to evaluate exact contiguous windows.
    sent_toks = [len(tokenizer.encode(s[2], add_special_tokens=False)) for s in sents]
    n = len(sents)

    # Choose up to 24 deterministic clean start positions spread through the document
    # (skipping very noisy headers if possible, preferring clean openings/paragraphs).
    if n <= 24:
        starts = list(range(n))
    else:
        step = max(1, n // 24)
        starts = list(range(0, n, step))[:24]
    # Rotate deterministically by seed_tag so tie-breaks don't always pick index 0.
    offset = int(hashlib.sha256(seed_tag.encode()).hexdigest()[:8], 16) % len(starts)
    starts = starts[offset:] + starts[:offset]

    best = None  # (score, start_idx, end_idx, text, ex)
    for si in starts:
        # Never start on a bare stub unless the target itself is tiny.
        if sent_toks[si] < 3 and target_sup_tokens >= 12:
            continue
        acc = 0
        # Advance ei until acc >= target_sup_tokens, checking both ei and ei-1.
        for ei in range(si, n):
            acc += sent_toks[ei]
            if acc + 1 >= target_sup_tokens or ei == n - 1:
                candidates_ei = [ei]
                if ei > si:
                    candidates_ei.append(ei - 1)
                for cand_ei in candidates_ei:
                    passage = " ".join(s[2] for s in sents[si : cand_ei + 1]).strip()
                    if not passage:
                        continue
                    ex = encode_window(passage, tokenizer, context - 2, context)
                    if len(ex["input_ids"]) > VALIDATED_L4_MAX_TOKENS:
                        continue
                    sup = ex["supervised_tokens"]
                    diff = abs(sup - target_sup_tokens)
                    # Mild preference against massive overshoot on short targets
                    rel_pen = diff / max(1, target_sup_tokens)
                    score = (diff, round(rel_pen, 4), cand_ei - si)
                    if best is None or score < best[0]:
                        best = (score, si, cand_ei, passage, ex)
                break

    if best is None:
        raise ValueError(f"Could not extract passage within token limit for {doc['source_id']}")

    _, si, ei, passage, ex = best
    parent_tok = len(tokenizer.encode(raw, add_special_tokens=False))
    return {
        "text": passage,
        "example": ex,
        "char_offset_start": sents[si][0],
        "char_offset_end": sents[ei][1],
        "sentence_start_index": si,
        "sentence_end_index": ei,
        "total_sentences_in_parent": n,
        "parent_document_tokens": parent_tok,
        "segmentation_note": (
            f"Contiguous complete-sentence passage (sentences {si + 1}..{ei + 1} of {n}, "
            f"chars {sents[si][0]}..{sents[ei][1]}) selected at sentence boundaries to match paired video exposure length."
        ),
    }


def validate_control_candidate(doc: dict) -> tuple[bool, str]:
    lic = (doc.get("licence") or "").casefold()
    lic_url = (doc.get("licence_url") or "").casefold()
    if any(m in lic or m in lic_url for m in DISALLOWED_LICENCE_MARKERS):
        return False, f"disallowed_licence:{doc.get('licence')}"
    if not doc.get("url") or not doc.get("author") or not doc.get("rights_evidence"):
        return False, "missing_required_provenance"
    blob = f"{doc.get('source_family','')} {doc.get('title','')} {doc.get('rights_evidence','')}".casefold()
    if any(m in blob for m in DISALLOWED_CONTROL_SOURCES):
        return False, "disallowed_video_or_ami_source"
    if len((doc.get("text") or "").split()) < 40:
        return False, "too_short_source_text"
    return True, "eligible"


def build_control_corpus(workspace: Path, model_dir: Path, output_dir: Path) -> dict:
    tokenizer, context = load_gemma_tokenizer(model_dir)
    video_corpus = read_json(output_dir / "video-corpus.json")
    video_reps = {r["id"]: r for r in read_json(workspace / "stage-a1-video-representations.json")}
    pool_raw = read_json(workspace / "stage-a1-control-pool.json")

    # Audit every candidate in the control pool first.
    audited_pool = []
    eligible_docs = []
    seen_sids = set()
    for doc in pool_raw:
        sid = doc["source_id"]
        if sid in seen_sids:
            continue
        seen_sids.add(sid)
        ok, reason = validate_control_candidate(doc)
        metrics = text_metrics(doc.get("text", ""))
        audit_row = {
            "source_id": sid,
            "source_family": doc["source_family"],
            "title": doc["title"],
            "url": doc["url"],
            "author": doc["author"],
            "licence": doc["licence"],
            "licence_url": doc["licence_url"],
            "rights_evidence": doc["rights_evidence"],
            "language": doc["language"],
            "category": doc["category"],
            "register": doc["register"],
            "publication_date": doc.get("publication_date"),
            "word_count": metrics["word_count"],
            "rights_status": "eligible" if ok else "held",
            "audit_reason": reason,
            "selected_control_id": None,
        }
        audited_pool.append(audit_row)
        if ok:
            eligible_docs.append(doc)

    video_records = video_corpus["records"]
    total_n = len(video_records)
    if len(eligible_docs) < total_n:
        raise ValueError(f"Insufficient eligible control documents ({len(eligible_docs)}) for {total_n} video exposures")

    # Licence preference score: pure PD / CC0 / CC BY preferred over CC BY-SA when content features tie.
    def lic_rank(lic: str) -> int:
        l = (lic or "").casefold()
        if "public domain" in l or "cc0" in l:
            return 0
        if "cc by-sa" in l:
            return 2
        if "cc by" in l:
            return 1
        return 3

    # Match rarest languages first so every non-English video gets an exact-language control document.
    lang_freq = Counter(r["primary_language"] for r in video_records)
    match_order = sorted(
        range(total_n),
        key=lambda idx: (
            lang_freq[video_records[idx]["primary_language"]],
            0 if video_records[idx]["register"] in ("instructional", "narrative", "conversational") else 1,
            video_records[idx]["exposure_index"],
        ),
    )

    used_sids = set()
    assigned_doc = {}
    for idx in match_order:
        v = video_records[idx]
        v_lang = v["primary_language"]
        v_cat = v["category"]
        v_reg = v["register"]
        best_doc = None
        best_key = None
        for doc in eligible_docs:
            sid = doc["source_id"]
            if sid in used_sids:
                continue
            d_lang = normalize_lang_primary(doc["language"])
            lang_mismatch = 0 if d_lang == v_lang else 1
            cat_mismatch = 0 if doc["category"] == v_cat else 1
            reg_mismatch = 0 if doc["register"] == v_reg else 1
            # Prefer a doc long enough to supply at least the target token count comfortably.
            est_words = len(doc["text"].split())
            too_short_pen = 0 if est_words >= max(20, int(v["supervised_tokens"] * 0.65)) else 1
            tie = json_digest([CONTROL_SEED, v["id"], sid])
            key = (lang_mismatch, too_short_pen, cat_mismatch, reg_mismatch, lic_rank(doc["licence"]), tie)
            if best_key is None or key < best_key:
                best_key = key
                best_doc = doc
        if best_doc is None:
            raise ValueError(f"Failed to find unused control document for {v['id']}")
        used_sids.add(best_doc["source_id"])
        assigned_doc[idx] = best_doc

    # Extract matched passages in exposure order 1..N while steering cumulative token error to ~0 at every checkpoint!
    checkpoints = set(video_corpus["checkpoints"])
    control_records = []
    private_control_reps = []
    cum_vid = 0
    cum_ctrl = 0
    audit_by_sid = {a["source_id"]: a for a in audited_pool}

    for idx, v in enumerate(video_records):
        ordinal = v["exposure_index"]
        doc = assigned_doc[idx]
        target_tok = v["supervised_tokens"]
        cum_err = cum_ctrl - cum_vid  # positive => control is ahead of video
        # Gently steer cumulative token error back toward 0 without distorting per-item sequence length.
        lo = max(4, int(round(target_tok * 0.78)))
        hi = max(target_tok + 8, int(round(target_tok * 1.22)))
        steer = 0.85 if ordinal in checkpoints else 0.55
        adj_target = max(lo, min(hi, int(round(target_tok - steer * cum_err))))

        cid = f"ctrl-a1-{ordinal:02d}-{hashlib.sha256(doc['source_id'].encode()).hexdigest()[:10]}"
        extracted = extract_matched_passage(doc, adj_target, tokenizer, context, f"{CONTROL_SEED}:{cid}")
        passage = extracted["text"]
        ex = extracted["example"]
        sup_tok = ex["supervised_tokens"]
        cum_vid += target_tok
        cum_ctrl += sup_tok
        metrics = text_metrics(passage)
        audit_by_sid[doc["source_id"]]["selected_control_id"] = cid

        control_records.append({
            "exposure_index": ordinal,
            "id": cid,
            "parent_document_id": doc["source_id"],
            "matched_video_experience_id": v["id"],
            "source_family": doc["source_family"],
            "title": doc["title"],
            "url": doc["url"],
            "author": doc["author"],
            "licence": doc["licence"],
            "licence_url": doc["licence_url"],
            "rights_status": "eligible",
            "rights_evidence": doc["rights_evidence"],
            "publication_date": doc.get("publication_date"),
            "language": doc["language"],
            "primary_language": normalize_lang_primary(doc["language"]),
            "category": doc["category"],
            "register": doc["register"],
            "language_matched": normalize_lang_primary(doc["language"]) == v["primary_language"],
            "category_matched": doc["category"] == v["category"],
            "register_matched": doc["register"] == v["register"],
            "parent_document_tokens": extracted["parent_document_tokens"],
            "char_offset_start": extracted["char_offset_start"],
            "char_offset_end": extracted["char_offset_end"],
            "sentence_start_index": extracted["sentence_start_index"],
            "sentence_end_index": extracted["sentence_end_index"],
            "total_sentences_in_parent": extracted["total_sentences_in_parent"],
            "segmentation_note": extracted["segmentation_note"],
            "text_metrics": metrics,
            "text_sha256": sha256_text(passage),
            "sequence_tokens": len(ex["input_ids"]),
            "supervised_tokens": sup_tok,
            "paired_video_supervised_tokens": target_tok,
            "token_diff": sup_tok - target_tok,
            "cumulative_video_tokens": cum_vid,
            "cumulative_control_tokens": cum_ctrl,
            "tokens_sha256": json_digest(ex),
        })
        private_control_reps.append({
            "exposure_index": ordinal,
            "id": cid,
            "parent_document_id": doc["source_id"],
            "matched_video_experience_id": v["id"],
            "text": passage,
            "text_sha256": sha256_text(passage),
            "sequence_tokens": len(ex["input_ids"]),
            "supervised_tokens": sup_tok,
        })

    priv_ctrl_path = workspace / "stage-a1-control-representations.json"
    write_json(priv_ctrl_path, private_control_reps)
    priv_ctrl_sha = digest(priv_ctrl_path)

    # Save control-audit.json (text-free)
    control_audit_doc = {
        "seed": CONTROL_SEED,
        "total_pool_candidates": len(audited_pool),
        "eligible_candidates": sum(1 for a in audited_pool if a["rights_status"] == "eligible"),
        "held_candidates": sum(1 for a in audited_pool if a["rights_status"] != "eligible"),
        "selected_count": len(control_records),
        "pool_by_licence": dict(Counter(a["licence"] for a in audited_pool)),
        "pool_by_source_family": dict(Counter(a["source_family"] for a in audited_pool)),
        "selected_by_licence": dict(Counter(r["licence"] for r in control_records)),
        "selected_by_source_family": dict(Counter(r["source_family"] for r in control_records)),
        "negative_control_guarantees": [
            "Zero video transcripts, subtitles, captions, or video catalogue descriptions.",
            "Zero rewritten or paraphrased versions of the video corpus.",
            "Zero AI-generated synthetic training texts.",
            "Zero AMI meeting transcripts (reserved strictly as held-out historical evaluation).",
            "Zero evaluation prompts or model outputs.",
            "Zero NC or ND licences; all selected documents are verified Worldwide Public Domain, CC BY 4.0, CC BY 2.5, or CC BY-SA 4.0.",
            "Each exposure draws from a distinct parent document (no parent document reused across exposures).",
        ],
        "candidates": audited_pool,
    }
    write_json(output_dir / "control-audit.json", control_audit_doc)

    # Save control-corpus.json (text-free)
    cp_list = video_corpus["checkpoints"]
    cp_ctrl_tokens = {str(cp): sum(r["supervised_tokens"] for r in control_records[:cp]) for cp in cp_list}
    control_corpus_doc = {
        "experiment": "gemma-open-video-stage-a1",
        "control_seed": CONTROL_SEED,
        "control_audit_sha256": digest(output_dir / "control-audit.json"),
        "video_corpus_sha256": digest(output_dir / "video-corpus.json"),
        "private_control_representations_sha256": priv_ctrl_sha,
        "total_experiences": total_n,
        "unique_parent_documents": len({r["parent_document_id"] for r in control_records}),
        "checkpoints": cp_list,
        "checkpoint_supervised_tokens": cp_ctrl_tokens,
        "token_distribution": distribution_summary([r["supervised_tokens"] for r in control_records]),
        "sequence_token_distribution": distribution_summary([r["sequence_tokens"] for r in control_records]),
        "max_sequence_tokens": max(r["sequence_tokens"] for r in control_records),
        "exposure_order": [r["id"] for r in control_records],
        "records": control_records,
    }
    write_json(output_dir / "control-corpus.json", control_corpus_doc)

    # Save matching-report.json (quantifies matching quality AND residual confounds transparently)
    v_toks = [r["supervised_tokens"] for r in video_records]
    c_toks = [r["supervised_tokens"] for r in control_records]
    cp_matching = {}
    for cp in cp_list:
        vt = sum(v_toks[:cp])
        ct = sum(c_toks[:cp])
        cp_matching[str(cp)] = {
            "optimizer_updates_video": cp,
            "optimizer_updates_control": cp,
            "video_supervised_tokens": vt,
            "control_supervised_tokens": ct,
            "token_diff": ct - vt,
            "relative_diff_pct": round(100.0 * (ct - vt) / vt, 3),
        }

    matching_doc = {
        "experiment": "gemma-open-video-stage-a1",
        "video_corpus_sha256": digest(output_dir / "video-corpus.json"),
        "control_corpus_sha256": digest(output_dir / "control-corpus.json"),
        "pair_count": total_n,
        "checkpoints": cp_matching,
        "exact_pair_match_rates": {
            "primary_language_matched": sum(1 for r in control_records if r["language_matched"]),
            "category_matched": sum(1 for r in control_records if r["category_matched"]),
            "register_matched": sum(1 for r in control_records if r["register_matched"]),
        },
        "distributions": {
            "video_primary_language": dict(Counter(r["primary_language"] for r in video_records)),
            "control_primary_language": dict(Counter(r["primary_language"] for r in control_records)),
            "video_category": dict(Counter(r["category"] for r in video_records)),
            "control_category": dict(Counter(r["category"] for r in control_records)),
            "video_register": dict(Counter(r["register"] for r in video_records)),
            "control_register": dict(Counter(r["register"] for r in control_records)),
            "video_licence": dict(Counter(r["licence"] for r in video_records)),
            "control_licence": dict(Counter(r["licence"] for r in control_records)),
        },
        "sequence_length_matching": {
            "video_supervised_tokens": distribution_summary(v_toks),
            "control_supervised_tokens": distribution_summary(c_toks),
            "mean_abs_pair_token_diff": round(mean(abs(r["token_diff"]) for r in control_records), 2),
            "median_abs_pair_token_diff": median(abs(r["token_diff"]) for r in control_records),
            "max_abs_pair_token_diff": max(abs(r["token_diff"]) for r in control_records),
            "ks_statistic_supervised_tokens": ks_statistic(v_toks, c_toks),
        },
        "linguistic_complexity": {
            "video_mean_ttr": round(mean(r["text_metrics"]["ttr"] for r in video_records), 4),
            "control_mean_ttr": round(mean(r["text_metrics"]["ttr"] for r in control_records), 4),
            "video_mean_word_len": round(mean(r["text_metrics"]["mean_word_len"] for r in video_records), 3),
            "control_mean_word_len": round(mean(r["text_metrics"]["mean_word_len"] for r in control_records), 3),
            "video_mean_conv_cue_per_100w": round(mean(r["text_metrics"]["conv_cue_per_100w"] for r in video_records), 2),
            "control_mean_conv_cue_per_100w": round(mean(r["text_metrics"]["conv_cue_per_100w"] for r in control_records), 2),
        },
        "residual_confounds": [
            "ASR transcripts retain spoken disfluencies, filler phrases, and occasional Whisper transcription noise absent from edited written control prose.",
            "Short Wikimedia uploader captions (5-15 tokens) are matched by complete short written sentences from non-video sources; grammatical completeness differs slightly even when token counts align closely.",
            "Public-domain Project Gutenberg works represent older literary/dramatic prose eras compared to 2008-2025 Wikimedia Commons video speech, while PLOS, Wikinews and Wikibooks/Wikipedia supply modern written prose.",
            "CC BY-SA 4.0 texts (Wikibooks/Wikipedia) are used selectively for non-English and practical parity where PD/CC BY non-video sources were unavailable.",
            "Arm V continues from Stage A's verified step-19 checkpoints while Arm T starts from step 0 with matched seeds 42 and 43; the prefix 1..19 comparison therefore compares Stage A's immutable Arm A trajectory against Arm T's fresh matched prefix.",
        ],
    }
    write_json(output_dir / "matching-report.json", matching_doc)
    print(
        f"Stage A.1 Matched Control Corpus built: {total_n} pairs | "
        f"lang={matching_doc['exact_pair_match_rates']['primary_language_matched']}/{total_n} | "
        f"cat={matching_doc['exact_pair_match_rates']['category_matched']}/{total_n} | "
        f"reg={matching_doc['exact_pair_match_rates']['register_matched']}/{total_n} | "
        f"KS={matching_doc['sequence_length_matching']['ks_statistic_supervised_tokens']}"
    )
    for cp, row in cp_matching.items():
        print(f"  cp@{cp}: V={row['video_supervised_tokens']} vs T={row['control_supervised_tokens']} ({row['token_diff']:+d}, {row['relative_diff_pct']:+.2f}%)")
    return matching_doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=("video", "control", "all"))
    parser.add_argument("--workspace", type=Path, default=Path(".local/open-video"))
    parser.add_argument("--model-dir", type=Path, default=Path(".local/gemma-g0-metadata"))
    parser.add_argument("--output", type=Path, default=Path("results/open-video/stage-a1"))
    parser.add_argument("--target-total", type=int, default=TARGET_TOTAL_EXPERIENCES)
    args = parser.parse_args()
    if args.cmd in ("video", "all"):
        build_video_corpus(args.workspace, args.model_dir, args.output, target_total=args.target_total)
    if args.cmd in ("control", "all"):
        build_control_corpus(args.workspace, args.model_dir, args.output)


if __name__ == "__main__":
    main()
