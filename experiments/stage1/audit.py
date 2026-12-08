"""Audit pinned corpora, locally retained inputs, and the Stage 1 ingestion pilot."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
from statistics import median

from experiments.phase2.audit_common_pile import COMMON_PILE_REVISION, detect_simple_script_lang, duration_bucket
from experiments.stage1.prepare_pilot import POOLS, SEED
from reelgpt.ingest import normalize_for_match, parse_srt_or_vtt, sha256_text
from reelgpt.run import digest, write_json

CORPORA = Path("corpora")
SHARDS = ("00000_youtube_commons.jsonl.gz", "00001_youtube_commons.jsonl.gz")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def distribution(values) -> dict:
    values = list(values)
    if not values:
        return {}
    return {"min": min(values), "median": median(values), "max": max(values)}


def summarize(rows: list[dict]) -> dict:
    media = [r["media"] for r in rows if r.get("media")]
    provenance = [r["provenance"] for r in rows]
    extraction = [r["extraction"] for r in rows if r.get("extraction")]
    channels = [tuple(sorted(r["included_channels"])) for r in rows]
    creators = Counter(
        (p.get("instance"), p.get("channel") or p.get("channel_id") or p.get("artist"))
        for p in provenance
        if p.get("channel") or p.get("channel_id") or p.get("artist")
    )
    dates = [
        p.get("published_at") or p.get("published_time") or p.get("uploaded_timestamp") or ""
        for p in provenance
    ]
    hashes = Counter(m["media_sha256"] for m in media)
    return {
        "records": len(rows),
        "duration_s": distribution(
            duration for r in rows
            if (duration := (r.get("media") or r["provenance"]).get("duration_s")) is not None
        ),
        "training_words": distribution(len((r.get("training_text") or "").split()) for r in rows),
        "channel_combinations": dict(Counter("+".join(c) or "none" for c in channels)),
        "textless_ids": [r["experience_id"] for r in rows if not r["has_text"]],
        "flagged_duplicates": {
            r["experience_id"]: r["accidental_duplicate_of"]
            for r in rows if r.get("accidental_duplicate_of")
        },
        "exact_media_duplicate_rows": sum(n - 1 for n in hashes.values()),
        "license_labels": dict(Counter(p.get("license") or "unknown" for p in provenance)),
        "discovery_buckets": dict(Counter(p["bucket"] for p in provenance if p.get("bucket"))),
        "declared_or_subtitle_languages": dict(Counter(p.get("language") or "unknown" for p in provenance)),
        "record_language_labels": dict(Counter(r.get("language") or "unknown" for r in rows)),
        "creators": len(creators),
        "largest_creator": max(creators.values(), default=0),
        "top_10_creator_rows": sum(n for _, n in creators.most_common(10)),
        "source_years": dict(sorted(Counter(d[:4] or "unknown" for d in dates).items())),
        "video_streams": sum(m["has_video"] for m in media),
        "audio_streams": sum(m["has_audio"] for m in media),
        "portrait_video": sum((m.get("height") or 0) > (m.get("width") or 0) for m in media),
        "retained_asr": sum(bool(e["asr"]["segments"]) for e in extraction),
        "asr_filtered_reasons": dict(Counter(e["asr"]["filtered_reason"] or "retained" for e in extraction)),
        "parsed_subtitles": sum(bool(e["subtitles"]) for e in extraction),
        "ocr_frames_sampled": sum(e["ocr"]["sampled_frames"] for e in extraction),
        "zero_ocr_frames_in_video": [
            r["experience_id"] for r in rows
            if r.get("media", {}).get("has_video") and not r["extraction"]["ocr"]["sampled_frames"]
        ],
    }


def retained_audit(root: Path, historical: dict[str, dict]) -> dict:
    results = {}
    for pool in POOLS:
        path = root / pool / "sources.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        old = historical[pool]
        media = [path.parent / r["local_path"] for r in rows]
        subs = [path.parent / r["subtitle_path"] for r in rows if r.get("subtitle_path")]
        mismatches = []
        for row, file in zip(rows, media):
            exp_id = row["experience_id"]
            if exp_id in old and file.is_file() and digest(file) != old[exp_id]["media"]["media_sha256"]:
                mismatches.append(exp_id)
        results[pool] = {
            "descriptors": len(rows),
            "missing_media": [str(f.relative_to(root)) for f in media if not f.is_file()],
            "missing_subtitles": [str(f.relative_to(root)) for f in subs if not f.is_file()],
            "subtitle_files": len(subs),
            "subtitle_files_with_parsed_cues": sum(
                bool(parse_srt_or_vtt(f.read_text(encoding="utf-8", errors="replace")))
                for f in subs if f.is_file()
            ),
            "media_bytes": sum(f.stat().st_size for f in media if f.is_file()),
            "media_hash_mismatches_with_corpus": mismatches,
            "without_historical_extraction": [r["experience_id"] for r in rows if r["experience_id"] not in old],
            "bucket_counts": dict(Counter(r["provenance"]["bucket"] for r in rows)),
        }
    return results


def common_pile_audit(root: Path) -> tuple[dict, list[dict]]:
    shards = {}
    rows = Counter()
    durations = Counter()
    licenses = Counter()
    short = {}
    for name in SHARDS:
        path = root / name
        shards[name] = {"sha256": digest(path), "bytes": path.stat().st_size}
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                rows[name] += 1
                duration = row.get("duration")
                durations[duration_bucket(duration)] += 1
                licenses[(row.get("metadata") or {}).get("license") or "unknown"] += 1
                if duration and 0 < duration <= 90:
                    short.setdefault(row["id"], row)
    transcripts = Counter(normalize_for_match(r.get("text") or "") for r in short.values())
    empty_words = transcripts.pop("", 0)
    creators = Counter(r["channel_id"] for r in short.values())
    sample = sorted(short.values(), key=lambda r: sha256_text(f"{SEED}:{r['id']}"))[:30]
    return {
        "revision": COMMON_PILE_REVISION,
        "shards": shards,
        "shard_rows": dict(rows),
        "durations": dict(durations),
        "licenses": dict(licenses),
        "short_videos": len(short),
        "short_with_text": sum(bool((r.get("text") or "").strip()) for r in short.values()),
        "short_without_normalized_words": empty_words,
        "short_repeat_normalized_transcript_rows": sum(n - 1 for n in transcripts.values()),
        "short_channels": len(creators),
        "short_top_10_creator_rows": sum(n for _, n in creators.most_common(10)),
        "short_language_heuristic": dict(Counter(detect_simple_script_lang(r.get("text") or "") for r in short.values())),
        "short_publication_years": dict(sorted(Counter(r["published_time"][:4] for r in short.values()).items())),
        "short_transcript_words": distribution(len((r.get("text") or "").split()) for r in short.values()),
        "sample_ids": [r["id"] for r in sample],
    }, sample


def pilot_item(row: dict, previous: dict) -> dict:
    provenance = row["provenance"]
    media = row["media"]
    extraction = row["extraction"]
    asr = extraction["asr"]
    ocr = extraction["ocr"]
    return {
        "experience_id": row["experience_id"],
        "source": provenance["source"],
        "url": provenance.get("page_url") or provenance["url"],
        "license": provenance["license"],
        "duration_s": media["duration_s"],
        "has_video": media["has_video"],
        "status": row["status"],
        "textless_reason": row["textless_reason"],
        "included_channels": row["included_channels"],
        "historical_included_channels": previous["included_channels"],
        "training_words": len((row["training_text"] or "").split()),
        "subtitle_cues": len(extraction["subtitles"]),
        "historical_subtitle_cues": len(previous["extraction"]["subtitles"]),
        "asr_filter_reason": asr["filtered_reason"],
        "asr_detected_language": asr["detected_language"],
        "record_language": row["language"],
        "historical_record_language": previous["language"],
        "asr_accepted_segments": len(asr["segments"]),
        "asr_mean_confidence": asr["mean_confidence"],
        "speech_merge_source": extraction["speech_merge"]["primary_source"],
        "ocr_frame_count": ocr["sampled_frames"],
        "ocr_observations": len(ocr["raw_observations"]),
        "duplicate_flag": row["accidental_duplicate_of"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--retained-root", type=Path, default=Path(".local"))
    parser.add_argument("--pilot-dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True)
    snapshot_paths = sorted(CORPORA.rglob("corpus.jsonl"))
    records = {}
    snapshots = {}
    for path in snapshot_paths:
        manifest = json.loads(path.with_name("manifest.json").read_text(encoding="utf-8"))
        if digest(path) != manifest["corpus_sha256"]:
            raise ValueError(f"Corpus digest changed for {path}")
        rows = read_jsonl(path)
        records[path.parent.name] = {r["experience_id"]: r for r in rows}
        snapshots[str(path.parent)] = summarize(rows) | {"sha256": manifest["corpus_sha256"]}
    retained = retained_audit(args.retained_root, {
        "phase2-peertube": records["peertube-ingested"],
        "overnight-media": records["video-ingested"],
    })
    common_pile, sample = common_pile_audit(args.retained_root / "phase2-commonpile")
    stream_ids = [
        r["provenance"]["video_id"] for name, stream in records.items() if name.startswith("cp-")
        for r in stream.values()
    ]
    common_pile["phase2_stream_rows"] = len(stream_ids)
    common_pile["phase2_unique_video_ids_across_streams"] = len(set(stream_ids))
    summary = {"snapshots": snapshots, "retained": retained, "common_pile_shards": common_pile}
    if args.pilot_dir:
        path = args.pilot_dir / "ingested" / "corpus.jsonl"
        rows = read_jsonl(path)
        errors_path = args.pilot_dir / "staged" / "stage-errors.json"
        errors = json.loads(errors_path.read_text(encoding="utf-8")) if errors_path.is_file() else []
        lock = json.loads((args.pilot_dir / "input-lock.json").read_text(encoding="utf-8"))
        expected = Counter(r["experience_id"] for r in lock["inputs"])
        observed = Counter(r["experience_id"] for r in rows + errors)
        if expected != observed:
            raise ValueError("Pilot inputs do not match extracted and failed items")
        historical_media = records["peertube-ingested"] | records["video-ingested"]
        summary["pilot"] = {
            "sha256": digest(path),
            "media_bytes": sum(r["media"]["size_bytes"] for r in rows),
            "media_seconds": round(sum(r["media"]["duration_s"] for r in rows), 3),
            "by_source": {
                p: summarize([r for r in rows if r["provenance"]["source"] == p])
                for p in sorted({r["provenance"]["source"] for r in rows})
            },
            "failed_experience_ids": [r["experience_id"] for r in errors],
        }
        write_json(args.output_dir / "pilot-observations.json", [
            pilot_item(r, historical_media[r["experience_id"]]) for r in rows
        ])
    write_json(args.output_dir / "audit.json", summary)
    write_json(args.output_dir / "common-pile-sample.json", sample)


if __name__ == "__main__":
    main()
