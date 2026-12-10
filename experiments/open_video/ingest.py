"""Rebuild the open-video pilot with private observations and text-free public receipts."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
from pathlib import Path
import re
import shutil
import subprocess
from urllib.parse import urlparse
import urllib.request

from experiments.gemma.e01.prepare import MODEL_HASHES, encode_window, verify_metadata
from experiments.gemma.e02.build_matrix import ARMS, LABELS, assemble
from experiments.gemma.validate import json_digest, read_json
from experiments.longitudinal.acquire_wikimedia import USER_AGENT
from experiments.open_video.audit import CHANNELS
from reelgpt.ingest import (
    RapidOCREngine, WhisperTranscriber, finalize_staged_item, flag_accidental_duplicates,
    normalize_for_match, sha256_text, stage_video_item,
)
from reelgpt.run import digest, write_json

DAY_WORDS = {"jumatatu", "jumanne", "jumatano", "alhamisi", "ijumaa", "jumamosi", "jumapili",
             "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}
VALIDATED_L4_MAX_TOKENS = 4969


def allowed_ocr(key, text):
    """Restrict extraction to reviewed original overlays, PD intertitles or demonstrator input."""
    if key.startswith("wm-supp-"):
        idx = key.split("-")[2]
        # Verified worldwide PD historical silent films:
        # - wm-supp-20 (De mergelindustrie, 1918-1925): retains original Dutch silent intertitles, excluding archive marks.
        # - wm-supp-22 (Un homme de tete, 1898): verified silent trick film with no 1898 intertitles (frame 0 is a modern
        #   DVD compilation title card and frame 3's 'HI' is a background false positive); yields zero in-scope OCR (textless).
        if idx == "20":
            norm = " ".join(text.casefold().split())
            return not any(mark in norm for mark in ("eye filmmuseum", "beeld en geluid", "youtube", "archive.org", "creativecommons"))
        if idx == "22":
            return False
        raise ValueError(f"Supplementary OCR has no review policy: {key}")
    idx = key.split("-")[1]
    normalized = " ".join(text.casefold().split())
    if idx == "107":
        return normalized in DAY_WORDS
    if idx == "072":
        return normalized == "guitar picks from a to z" or normalized.startswith(("material:", "thickness", "price:"))
    if idx == "045":
        return bool(re.match(r"^(mediterranean braised|green beans|made in your|transfer|sprinkle|"
                             r"add |cook |cover |heat |simmer |stir |serve |reduce |bake |season )", normalized))
    if idx in {"043", "057"}:
        compact = normalized.replace(" ", "")
        # Preserve typed algebra or a function expression. Reject menu words and icon echoes.
        return bool(re.fullmatch(r"(?:[fgh]\(x\)=)?(?:factor|expand)?[()x²³⁴1-9+*^=.,−-]+", compact)
                    and any(char in compact for char in "()=+−-"))
    raise ValueError(f"OCR has no allowlist: {key}")


def file_sha1(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha1").hexdigest()


def materialize(candidate, path, expected_sha256):
    expected_sha1 = candidate.get("expected_sha1")
    if not path.is_file():
        part = path.with_suffix(path.suffix + ".part")
        request = urllib.request.Request(candidate["asset_url"], headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=120) as source, part.open("wb") as out:
                shutil.copyfileobj(source, out, length=1024 * 1024)
            if part.stat().st_size != candidate["size_bytes"] or (
                expected_sha256 is not None and digest(part) != expected_sha256
            ) or (
                expected_sha1 is not None and file_sha1(part) != expected_sha1
            ):
                raise ValueError(f"Downloaded bytes differ: {candidate['id']}")
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)
    if path.stat().st_size != candidate["size_bytes"] or (
        expected_sha256 is not None and digest(path) != expected_sha256
    ) or (
        expected_sha1 is not None and file_sha1(path) != expected_sha1
    ):
        raise ValueError(f"Retained bytes differ: {candidate['id']}")


def within_scope(staged, channels):
    result = dict(staged)
    if "caption" not in channels:
        result["raw_caption"] = result["caption"] = None
    if "asr" not in channels:
        result["audio_file"] = None
    if "subtitles" not in channels:
        result["subtitle_source"], result["subtitles"] = "none", []
    result["raw_ocr"] = [o for o in result["raw_ocr"]
                         if "ocr" in channels and allowed_ocr(result["experience_id"], o["text"])]
    return result


def format_record(staged, audio_dir, transcriber, channels):
    result = finalize_staged_item(within_scope(staged, channels), audio_dir=audio_dir, transcriber=transcriber)
    if "asr" not in channels:
        result["extraction"]["asr"]["filtered_reason"] = "outside_rights_scope"
    return result


def _render_arm_units(units, arm):
    """Render an ordered slice of (kind, text, time_decimal_or_none) into the target arm view."""
    if arm in ("A", "B"):
        plain = {"caption": "", "speech": [], "ocr": []}
        for kind, text, _ in units:
            if kind == "caption":
                plain["caption"] = text
            else:
                plain[kind].append(text)
        blocks = {
            "caption": plain["caption"],
            "speech": " ".join(plain["speech"]),
            "ocr": "\n".join(plain["ocr"]),
        }
        if arm == "A":
            return "\n\n".join(text for text in blocks.values() if text)
        return "\n\n".join(f"{LABELS[k]}\n{text}" for k, text in blocks.items() if text)
    lines = []
    for kind, text, when in units:
        if kind == "caption":
            lines.append(f"{LABELS['caption']}\n{text}")
        else:
            label = LABELS[kind]
            if arm == "D" and when is not None:
                label += f" @{when.normalize():f}s"
            lines.append(f"{label} {text}")
    return "\n".join(lines)


def segment_ordered_units(experience_id, groups, arm, tokenizer, max_sequence_tokens):
    """Deterministically segment an oversized experience along observation boundaries without silent truncation.

    Each returned segment preserves parent_experience_id, segment_index, segment_count,
    source_time_range_s (min/max observed seconds within the segment, or null if untimed),
    and the rendered representation text. Never silently truncates observations.
    """
    timed = [(when, kind, text) for kind in ("speech", "ocr") for text, when in groups[kind]]
    timed.sort(key=lambda row: (row[0] is None, row[0]))
    ordered = [("caption", text, None) for text, _ in groups["caption"]] + [
        (kind, text, when) for when, kind, text in timed
    ]
    if not ordered:
        return []

    def token_len(text):
        return len(tokenizer.encode(text, add_special_tokens=False)) + 2  # BOS + EOS

    full_text = _render_arm_units(ordered, arm)
    if token_len(full_text) <= max_sequence_tokens:
        times = [float(w) for _, _, w in ordered if w is not None]
        return [{
            "parent_experience_id": experience_id,
            "segment_index": 0,
            "segment_count": 1,
            "source_time_range_s": [min(times), max(times)] if times else None,
            "observation_count": len(ordered),
            "sequence_tokens": token_len(full_text),
            "text": full_text,
        }]

    chunks = []
    current = []
    for unit in ordered:
        candidate = current + [unit]
        cand_text = _render_arm_units(candidate, arm)
        if current and token_len(cand_text) > max_sequence_tokens:
            chunks.append(current)
            current = [unit]
        else:
            current = candidate
        # If a single observation alone exceeds max_sequence_tokens, split deterministically on token IDs.
        if len(current) == 1 and token_len(_render_arm_units(current, arm)) > max_sequence_tokens:
            kind, text, when = current[0]
            overhead = token_len(_render_arm_units([(kind, "", when)], arm))
            budget = max(1, max_sequence_tokens - overhead)
            ids = tokenizer.encode(text, add_special_tokens=False)
            for pos in range(0, len(ids), budget):
                piece = tokenizer.decode(ids[pos : pos + budget], skip_special_tokens=True).strip()
                if piece:
                    chunks.append([(kind, piece, when)])
            current = []
    if current:
        chunks.append(current)

    total = len(chunks)
    out = []
    for idx, chunk in enumerate(chunks):
        rendered = _render_arm_units(chunk, arm)
        times = [float(w) for _, _, w in chunk if w is not None]
        out.append({
            "parent_experience_id": experience_id,
            "segment_index": idx,
            "segment_count": total,
            "source_time_range_s": [min(times), max(times)] if times else None,
            "observation_count": len(chunk),
            "sequence_tokens": token_len(rendered),
            "text": rendered,
        })
    return out


def load_all_rights(output):
    rights = {}
    for name in ("commons", "commons-supplement", "netflix"):
        path = output / f"{name}-audit.json"
        if path.is_file():
            for rec in read_json(path)["records"]:
                rights[rec["id"]] = rec
    return rights


def extract(root, archive, output, use_cache=False, only_source=None):
    import torch

    selection = read_json(output / "selection.json")
    candidates = {row["id"]: row for row in selection["candidate_pool"] if row["selection"] == "selected"}
    rights = load_all_rights(output)
    evidence = {r["id"]: r["page"] for r in read_json(root / "commons-evidence.json")["records"]}
    supp_cands_path = root / "supp-candidates.json"
    supp_evidence = {}
    if supp_cands_path.is_file():
        supp_by_pid = {str(c["page"]["pageid"]): c["page"] for c in read_json(supp_cands_path)}
        for eid, r in rights.items():
            if r.get("cohort") == "supplementary":
                supp_evidence[eid] = supp_by_pid.get(str(r["source_id"]))
    captions = read_json(root / "creator-captions.json")
    supp_subs_path = root / "supp-subtitles.json"
    supp_subtitles = read_json(supp_subs_path) if supp_subs_path.is_file() else {}
    sources = {s["experience_id"]: s for s in read_json(archive / "sources.json")} if archive.exists() else {}
    historical_lock = output / "corpus.json"
    published_hashes = {r["id"]: r["media"]["media_sha256"] for r in read_json(historical_lock)["records"]} \
        if historical_lock.is_file() else {}
    raw = root / "observations"
    raw.mkdir(exist_ok=True)
    media_dir = root / "media"
    media_dir.mkdir(exist_ok=True)
    audio_dir = root / "audio"
    audio_dir.mkdir(exist_ok=True)
    transcriber = ocr_engine = None
    torch.set_num_threads(4)
    for key in selection["synthetic_intake_order"]:
        row = candidates[key]
        if only_source and row["source"] != only_source:
            continue
        record_path = raw / f"{key}.json"
        if use_cache and record_path.is_file():
            cached = read_json(record_path)
            if cached.get("rights_record_sha256") == row["rights_record_sha256"]:
                continue
        if rights[key]["status"] != "eligible" or json_digest(rights[key]) != row["rights_record_sha256"]:
            raise ValueError(f"Rights freeze differs: {key}")
        channels = set(row["channels"])
        if "asr" in channels and transcriber is None:
            transcriber = WhisperTranscriber(local_files_only=True)
        if "ocr" in channels and ocr_engine is None:
            ocr_engine = RapidOCREngine(threads=2)
        retained = archive / sources[key]["local_path"] if key in sources else None
        if retained is not None and retained.is_file():
            media_path = retained
        elif key == "nf-cosmos-first-cycle-sdr" and (root / "cosmos-sdr.mp4").is_file():
            media_path = root / "cosmos-sdr.mp4"
        else:
            ext = Path(urlparse(row["asset_url"]).path).suffix or (".webm" if key.startswith("wm-") else ".mp4")
            media_path = media_dir / f"{key}{ext}"
        materialize(row, media_path, row["expected_sha256"] or published_hashes.get(key))
        public_source = {
            "source": row["source"], "cohort": row.get("cohort"),
            "url": row["asset_url"], "language": row["language"],
            "rights_record_sha256": row["rights_record_sha256"],
        }
        caption = captions.get(key) if "caption" in channels else None
        if "caption" in channels and json_digest(caption) != rights[key]["initial_caption_sha256"]:
            raise ValueError(f"Creator caption differs: {key}")
        ext_subs = supp_subtitles.get(key) if "subtitles" in channels else None
        if "subtitles" in channels:
            tt_meta = rights[key].get("approved_timedtext") or {}
            if not ext_subs or json_digest(ext_subs) != tt_meta.get("content_sha256"):
                raise ValueError(f"Approved TimedText differs: {key}")
        print(f"Ingesting {key}", flush=True)
        try:
            staged = stage_video_item(
                media_path, experience_id=key, provenance=public_source, audio_dir=audio_dir,
                raw_caption=caption, external_subtitles_text=ext_subs,
                ocr_engine=ocr_engine if "ocr" in channels else None,
                max_ocr_frames=8, extract_audio="asr" in channels, extract_subtitles="subtitles" in channels,
            )
            result = format_record(staged, audio_dir, transcriber if "asr" in channels else None, channels)
        finally:
            (audio_dir / f"{key}.wav").unlink(missing_ok=True)
        page = evidence.get(key) or supp_evidence.get(key)
        description = None
        if page:
            info_list = page.get("imageinfo") or page.get("videoinfo") or []
            if info_list:
                description = info_list[0].get("extmetadata", {}).get("ImageDescription", {}).get("value")
        write_json(record_path, {
            "id": key, "title": rights[key]["title"], "source_description": description,
            "rights_record_sha256": row["rights_record_sha256"], "approved_channels": sorted(channels),
            "raw_staged": staged, "processed": result,
        })


def make_corpus(root, output, model_dir):
    from transformers import PreTrainedTokenizerFast

    context = verify_metadata(model_dir)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(model_dir / "tokenizer.json"),
                                       bos_token="<bos>", eos_token="<eos>")
    selection = read_json(output / "selection.json")
    rights = load_all_rights(output)
    records, summaries, representations = [], {}, []
    for key in selection["synthetic_intake_order"]:
        raw_file = root / "observations" / f"{key}.json"
        raw = read_json(raw_file)
        approved = raw["processed"]
        media = approved["media"]
        extraction = approved["extraction"]
        row = rights[key]
        if row["status"] != "eligible" or json_digest(row) != raw["rights_record_sha256"]:
            raise ValueError(f"Rights freeze differs: {key}")
        texts, groups = assemble(extraction, media["duration_s"], legacy_containment=False)
        records.append({**approved, "content_sha256": sha256_text(normalize_for_match(texts["A"]) or texts["A"])
                        if texts["A"] else None})
        representations.append({"id": key, "representations": {ARMS[a]: t or None for a, t in texts.items()}})
        counts = {}
        for arm, value in texts.items():
            if value:
                encoded = encode_window(value, tokenizer, context - 2, context)
                seq_len = len(encoded["input_ids"])
                segs_l4 = segment_ordered_units(key, groups, arm, tokenizer, VALIDATED_L4_MAX_TOKENS)
                counts[ARMS[arm]] = {
                    "sha256": hashlib.sha256(value.encode()).hexdigest(),
                    "sequence_tokens": seq_len,
                    "supervised_tokens": encoded["supervised_tokens"],
                    "exceeds_model_context": seq_len > context,
                    "exceeds_validated_l4_envelope": seq_len > VALIDATED_L4_MAX_TOKENS,
                    "deterministic_segments_at_l4_envelope": len(segs_l4),
                }
        asr = extraction["asr"]
        ocr = extraction["ocr"]
        counts_by_channel = {
            "caption": int(bool(extraction["caption"])),
            "subtitles": len(extraction["subtitles"]),
            "asr": len(asr["segments"]),
            "ocr": len(ocr["items"]),
        }
        src_tokens = max(0, counts.get("concat", {}).get("supervised_tokens", 1) - 1) if texts["A"] else 0
        weak_flag = bool(texts["A"]) and src_tokens < 20
        if not texts["A"]:
            status = "textless"
            reason = "no_eligible_observation_extracted"
        elif weak_flag:
            status = "weakly_informative"
            reason = "eligible_text_under_20_tokens"
        else:
            status = "text_bearing"
            reason = "eligible_text_extracted"

        summaries[key] = {
            "id": key,
            "source": approved["provenance"]["source"],
            "cohort": row.get("cohort") or ("netflix" if approved["provenance"]["source"] == "Netflix Open Content" else "historical"),
            "source_id": row.get("source_id", row.get("asset")),
            "title": row["title"],
            "attribution": row["artist"],
            "asset_url": approved["provenance"]["url"],
            "source_page": row.get("page_url") or row["evidence"][2],
            "license_name": row.get("media_licence") or "CC BY 3.0 / CC BY 4.0",
            "license_urls": row.get("licenses") or [row["media_licence_url"]],
            "creator_caption_licence_url": row.get("caption_licence_url"),
            "rights_status": row["status"],
            "rights_record_sha256": raw["rights_record_sha256"],
            "eligible_channels": raw["approved_channels"],
            "not_in_scope": sorted(set(CHANNELS) - set(raw["approved_channels"])),
            "category": row["category"],
            "media": media,
            "language": approved["language"],
            "language_evidence": approved["provenance"]["language"],
            "asr_language": asr["detected_language"],
            "private_observation_file_sha256": digest(raw_file),
            "channel_counts_before_cross_channel_dedup": counts_by_channel,
            "channels_in_representation": [kind for kind, entries in groups.items() if entries],
            "speech_primary_source": extraction["speech_merge"]["primary_source"],
            "speech_suppressed_asr_overlaps": extraction["speech_merge"]["suppressed_asr_count"],
            "asr_raw_segments": len(asr["raw_segments"]),
            "asr_mean_confidence": asr["mean_confidence"],
            "asr_status": asr["filtered_reason"],
            "subtitle_source": extraction["subtitle_source"],
            "ocr_frames": raw["raw_staged"]["sampled_frames"],
            "raw_ocr_detections": len(raw["raw_staged"]["raw_ocr"]),
            "ocr_detections_in_scope": ocr["raw_count"],
            "representations": counts,
            "source_text_tokens": src_tokens,
            "has_text": bool(texts["A"]),
            "status": status,
            "processing_reason": reason,
        }
    ordered = []
    for item in flag_accidental_duplicates(records):
        summary = summaries[item["experience_id"]]
        summary["accidental_duplicate_of"] = item["accidental_duplicate_of"]
        if item["accidental_duplicate_of"]:
            summary["processing_reason"] = "accidental_duplicate"
        if summary["has_text"] and not item["accidental_duplicate_of"]:
            ordered.append(item["experience_id"])
    private_reps = root / "representations.json"
    write_json(private_reps, representations)
    audit_hashes = {}
    for source in ("commons", "commons-supplement", "netflix"):
        p = output / f"{source}-audit.json"
        if p.is_file():
            audit_hashes[source] = digest(p)
    arm_totals = {
        arm_name: {
            "supervised_tokens": sum(
                item["representations"].get(arm_name, {}).get("supervised_tokens", 0)
                for item in summaries.values()
            ),
            "max_sequence_tokens": max(
                (item["representations"].get(arm_name, {}).get("sequence_tokens", 0)
                 for item in summaries.values()),
                default=0,
            ),
            "overflows_model_context": sum(
                int(item["representations"].get(arm_name, {}).get("exceeds_model_context", False))
                for item in summaries.values()
            ),
            "overflows_validated_l4_envelope": sum(
                int(item["representations"].get(arm_name, {}).get("exceeds_validated_l4_envelope", False))
                for item in summaries.values()
            ),
        }
        for arm_name in ARMS.values()
    }
    write_json(output / "corpus.json", {
        "selection_sha256": digest(output / "selection.json"),
        "rights_audit_hashes": audit_hashes,
        "private_representations_sha256": digest(private_reps),
        "model": "google/gemma-4-E2B-it",
        "revision": "4adf15748de9e1a0097b6274cee9c15836c41c37",
        "model_metadata_checksums_sha256": digest(MODEL_HASHES),
        "context": context,
        "validated_l4_envelope_tokens": VALIDATED_L4_MAX_TOKENS,
        "sequence_policy": "BOS + full approved text + EOS; no padding, no silent truncation; deterministic ordered segmentation available if any sequence exceeds target envelope",
        "extraction": {
            "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
            "torch": version("torch"), "transformers": version("transformers"),
            "tokenizers": version("tokenizers"), "rapidocr": version("rapidocr-onnxruntime"),
            "onnxruntime": version("onnxruntime"), "whisper_id": WhisperTranscriber.model_id,
            "whisper_revision": WhisperTranscriber.revision, "whisper_device": "cpu",
            "whisper_precision": "float32", "torch_threads": 4, "ocr_threads": 2, "max_ocr_frames": 8,
            "min_ocr_confidence": 0.55,
            "formatter": "E02 formats with E03 directional selection and consecutive n-gram ASR loop guard",
        },
        "arm_totals": arm_totals,
        "status_counts": dict(Counter(item["status"] for item in summaries.values())),
        "text_bearing_total": sum(1 for item in summaries.values() if item["has_text"]),
        "proposed_exposure_order": ordered,
        "records": list(summaries.values()),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("extract", "manifest"))
    parser.add_argument("--workspace", type=Path, default=Path(".local/open-video"))
    parser.add_argument("--archive", type=Path, default=Path(".local/overnight-media"))
    parser.add_argument("--output", type=Path, default=Path("results/open-video"))
    parser.add_argument("--model-metadata", type=Path, default=Path(".local/gemma-g0-metadata"))
    parser.add_argument("--use-cache", action="store_true")
    parser.add_argument("--only-source", choices=("Wikimedia Commons", "Netflix Open Content"))
    args = parser.parse_args()
    if args.step == "extract":
        extract(args.workspace, args.archive, args.output, args.use_cache, args.only_source)
    else:
        make_corpus(args.workspace, args.output, args.model_metadata)


if __name__ == "__main__":
    main()
