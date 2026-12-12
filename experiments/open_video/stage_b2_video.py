"""Audit, download and full CPU ingestion for Open Video Stage B.2 (Food/Cooking & Science/Technology)."""

from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import re
import time
from urllib.parse import urljoin, urlparse

from experiments.gemma.validate import json_digest, read_json
from experiments.open_video.audit import CHANNELS, COMMONS, plain
from experiments.open_video.stage_a1_video import download_verified
from reelgpt.ingest import (
    RapidOCREngine,
    WhisperTranscriber,
    finalize_staged_item,
    format_training_representations,
    stage_video_item,
)
from reelgpt.run import write_json

REVIEW = Path(__file__).with_name("stage_b2_review.json")

CACHED_POOL_FILES = (
    "stage-a2-food-pool.json",
    "stage-a2-food-pool-extra.json",
    "stage-a2-food-pool-extra2.json",
    "stage-a2-scitech-pool.json",
    "stage-a2-scitech-pool-extra.json",
)
NEW_POOL_FILES = (
    "stage-b2-food-pool.json",
    "stage-b2-food-reviewed-pool.json",
    "stage-b2-food-deep-pool.json",
    "stage-b2-food-channels-pool.json",
    "stage-b2-food-paginated-pool.json",
    "stage-b2-food-cats-en-pool.json",
    "stage-b2-food-extra-pool.json",
    "stage-b2-food-vimeo-yt-pool.json",
    "stage-b2-food-bonus-pool.json",
    "stage-b2-scitech-pool.json",
    "stage-b2-scitech-reviewed-pool.json",
)


def load_pools(workspace: Path) -> tuple[dict[int, dict], set[int]]:
    """Load cached Stage A.2 and new Stage B.2 raw Commons candidate pools."""
    cached_pids: set[int] = set()
    by_pid: dict[int, dict] = {}
    for fn in CACHED_POOL_FILES:
        p = workspace / fn
        if p.is_file():
            for row in read_json(p):
                pid = int(row["page"]["pageid"])
                by_pid[pid] = row
                cached_pids.add(pid)
    for fn in NEW_POOL_FILES:
        p = workspace / fn
        if p.is_file():
            for row in read_json(p):
                pid = int(row["page"]["pageid"])
                if pid not in by_pid:
                    by_pid[pid] = row
    return by_pid, cached_pids


def load_prior_audited_ids() -> tuple[set[int], set[str]]:
    prior_pids: set[int] = set()
    prior_sha1s: set[str] = set()
    for p in (
        Path("results/open-video/commons-audit.json"),
        Path("results/open-video/commons-supplement-audit.json"),
        Path("results/open-video/stage-a1/commons-expansion-audit.json"),
        Path("results/open-video/stage-a2/rights-audit.json"),
    ):
        if p.is_file():
            for rec in read_json(p).get("records", []):
                if rec.get("source_id") is not None:
                    prior_pids.add(int(rec["source_id"]))
                if rec.get("file_sha1"):
                    prior_sha1s.add(rec["file_sha1"])
    return prior_pids, prior_sha1s


def _build_record(
    pid: int,
    cand: dict,
    eid: str,
    cohort: str,
    pool_origin: str,
    status: str,
    theme: str | None,
    channels: list[str],
    language: str | None,
    reason: str,
) -> dict:
    page = cand["page"]
    vi = page["videoinfo"][0]
    rev = page["revisions"][0]
    metadata = {k: str(v.get("value", "")) for k, v in vi.get("extmetadata", {}).items()}
    slot = rev["slots"]["main"]
    markup = slot.get("content") or slot.get("*", "")

    lic_short = metadata.get("LicenseShortName", "")
    lic_url = metadata.get("LicenseUrl", "")
    if lic_short == "Public domain" and not lic_url:
        lic_url = "https://creativecommons.org/publicdomain/mark/1.0/"
    if lic_short == "CC0" and not lic_url:
        lic_url = "https://creativecommons.org/publicdomain/zero/1.0/"
    if status == "eligible":
        low = f"{lic_short} {lic_url}".lower()
        if any(bad in low for bad in ("nc", "nd", "non-commercial", "fair use")):
            raise ValueError(f"Forbidden licence on eligible Stage B.2 record {eid}: {lic_short}")
        if not lic_url or not channels:
            raise ValueError(f"Eligible Stage B.2 record lacks licence URL or channels: {eid}")

    source_line = re.search(r"(?im)^\|\s*source\s*=\s*([^\n]+)", markup)
    review_lines = [
        line.strip()
        for line in markup.splitlines()
        if ("review" in line.lower() and "{{" in line)
    ]
    return {
        "id": eid,
        "source": "Wikimedia Commons",
        "cohort": cohort,
        "pool_origin": pool_origin,
        "theme": theme,
        "discovery_query_name": cand["query_name"],
        "discovery_query": cand["query"],
        "source_id": pid,
        "title": page["title"],
        "page_url": vi["descriptionurl"],
        "asset_url": vi["url"].split("?")[0],
        "file_uploaded_at": vi["timestamp"],
        "publication_date": plain(metadata.get("DateTimeOriginal", "")) or None,
        "file_sha1": vi["sha1"],
        "file_size_bytes": vi["size"],
        "duration_s": vi.get("duration"),
        "mime": vi.get("mime"),
        "artist": plain(metadata.get("Artist", "")),
        "credit": plain(metadata.get("Credit", "")),
        "current_revision_url": urljoin(COMMONS, f"w/index.php?oldid={rev['revid']}"),
        "current_revision_sha256": json_digest(markup),
        "media_licence": lic_short,
        "media_licence_marker": metadata.get("License"),
        "media_licence_url": lic_url,
        "original_source_reference": source_line[1].strip() if source_line else None,
        "licence_review_markers": review_lines,
        "catalogue_description_sha256": json_digest(metadata.get("ImageDescription")),
        "description_role": "separate page metadata; not selected for training",
        "status": status,
        "reason": reason,
        "channels": {
            ch: "private_training_candidate" if ch in channels else "excluded_or_absent"
            for ch in CHANNELS
        },
        "language_evidence": language,
    }


def audit_stage_b2(workspace: Path, output_dir: Path) -> dict:
    review = read_json(REVIEW)
    pools, cached_pids = load_pools(workspace)
    prior_pids, prior_sha1s = load_prior_audited_ids()

    seen_sha1s = set(prior_sha1s)
    records: list[dict] = []

    # 1. All newly eligible Stage B.2 candidates (with strict zero-collision checks).
    theme_counters = Counter()
    for pid_s in sorted(review["eligible_new"], key=int):
        pid = int(pid_s)
        if pid in prior_pids:
            raise ValueError(f"Eligible Stage B.2 pageid {pid} collides with prior audit")
        if pid not in pools:
            raise ValueError(f"Eligible Stage B.2 pageid {pid} missing from raw Commons pools")
        theme, channels, language, reason = review["eligible_new"][pid_s]
        cand = pools[pid]
        sha1 = cand["page"]["videoinfo"][0]["sha1"]
        if sha1 in seen_sha1s:
            raise ValueError(f"Eligible Stage B.2 pageid {pid} collides on file_sha1 {sha1}")
        seen_sha1s.add(sha1)
        theme_counters[theme] += 1
        eid = f"wm-b2-{theme}-{theme_counters[theme]:02d}-{sha1[:10]}"
        origin = "cached_stage_a2_pool" if pid in cached_pids else "stage_b2_commons_expansion"
        records.append(
            _build_record(
                pid, cand, eid, "stage_b2_expansion", origin, "eligible",
                theme, channels, language, reason,
            )
        )

    # 2. All cached Stage A.2 exhausted non-eligible items (full records for 100% cache auditability)
    #    plus summarized dispositions for newly discovered provisional/held rights failures.
    cached_non_elig_idx = 0
    new_non_elig_buckets: list[dict] = []
    cached_seen = {r["source_id"] for r in records if r["pool_origin"] == "cached_stage_a2_pool"}

    for status in ("provisional", "held"):
        for pids_str, reason in review[status]:
            pids = [int(x) for x in pids_str.split()]
            cached_group = [p for p in pids if p in cached_pids and p not in prior_pids]
            new_group = [p for p in pids if p not in cached_pids and p not in prior_pids]
            for pid in sorted(cached_group):
                if pid in cached_seen:
                    continue
                cached_seen.add(pid)
                cached_non_elig_idx += 1
                cand = pools[pid]
                sha1 = cand["page"]["videoinfo"][0]["sha1"]
                eid = f"wm-b2-cached-{status[:4]}-{cached_non_elig_idx:03d}-{sha1[:10]}"
                records.append(
                    _build_record(
                        pid, cand, eid, "stage_a2_cached_exhaustion", "cached_stage_a2_pool",
                        status, None, [], None, reason,
                    )
                )
            if new_group:
                new_non_elig_buckets.append({
                    "status": status,
                    "count": len(new_group),
                    "reason": reason,
                    "pageids_sha256": json_digest(sorted(new_group)),
                    "sample_pageids": sorted(new_group)[:10],
                })

    # Verify 100% exhaustion of cached Stage A.2 unreviewed pageids!
    unreviewed_cached_expected = cached_pids - prior_pids
    if cached_seen != unreviewed_cached_expected:
        missing = sorted(unreviewed_cached_expected - cached_seen)
        raise ValueError(f"Cached Stage A.2 pool not fully exhausted; missing {len(missing)} pageids: {missing[:10]}")

    audit_doc = {
        "date": review["date"],
        "purpose": review["purpose"],
        "technical_bounds": review["technical_bounds"],
        "cached_stage_a2_exhaustion": {
            "total_unreviewed_cached_pageids": len(unreviewed_cached_expected),
            "audited_cached_pageids": len(cached_seen),
            "exhaustion_complete": True,
            "cached_status_counts": dict(
                Counter(r["status"] for r in records if r["pool_origin"] == "cached_stage_a2_pool")
            ),
        },
        "new_stage_b2_discovery_summary": review["new_stage_b2_discovery_summary"],
        "new_stage_b2_non_eligible_buckets": new_non_elig_buckets,
        "reused_stage_a2_unused_eligible": review["reused_stage_a2_unused_eligible"],
        "reused_stage_a_a1_eligible": review["reused_stage_a_a1_eligible"],
        "record_status_counts": dict(Counter(r["status"] for r in records)),
        "eligible_by_theme": dict(Counter(r["theme"] for r in records if r["status"] == "eligible")),
        "eligible_by_origin": dict(Counter(r["pool_origin"] for r in records if r["status"] == "eligible")),
        "eligible_by_licence": dict(Counter(r["media_licence"] for r in records if r["status"] == "eligible")),
        "records": records,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "rights-audit.json", audit_doc)
    print(
        "Audited Stage B.2:",
        audit_doc["record_status_counts"],
        "eligible_by_theme:", audit_doc["eligible_by_theme"],
        "cached_exhausted:", audit_doc["cached_stage_a2_exhaustion"]["cached_status_counts"],
    )
    return audit_doc


def _download_resilient(url: str, media_path: Path, size: int, sha1: str, retries: int = 6) -> tuple[bool, str | None]:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            download_verified(url, media_path, size, sha1)
            return True, None
        except Exception as exc:
            last_err = str(exc)
            wait = min(60, 4 * attempt)
            print(f"  [attempt {attempt}/{retries}] download failed for {media_path.name}: {exc}; sleeping {wait}s", flush=True)
            time.sleep(wait)
    print(f"  WARNING: skipping {media_path.name} after {retries} download failures", flush=True)
    return False, last_err


def download_stage_b2(workspace: Path, output_dir: Path, theme: str = "") -> None:
    audit_doc = read_json(output_dir / "rights-audit.json")
    media_dir = workspace / "stage-b2-media"
    media_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    elig = [
        r for r in audit_doc["records"]
        if r["status"] == "eligible" and (not theme or r["theme"] == theme)
    ]
    missing = []
    for rec in elig:
        ext = Path(urlparse(rec["asset_url"]).path).suffix or ".webm"
        media_path = media_dir / f"{rec['id']}{ext}"
        if not (media_path.is_file() and media_path.stat().st_size == rec["file_size_bytes"]):
            missing.append((rec, media_path))

    print(
        f"Downloading {len(missing)} missing Stage B.2 media files "
        f"(out of {len(elig)} eligible, theme={theme or 'all'})...",
        flush=True,
    )
    failures = []
    t0 = time.perf_counter()
    for i, (rec, media_path) in enumerate(missing, 1):
        print(
            f"[{i:3d}/{len(missing)}] {rec['id']} ({rec['theme']}, "
            f"{rec['file_size_bytes'] / 1024**2:.1f} MiB, {rec['duration_s']:.0f}s)...",
            flush=True,
        )
        ok, err = _download_resilient(rec["asset_url"], media_path, rec["file_size_bytes"], rec["file_sha1"])
        if not ok:
            failures.append({"id": rec["id"], "theme": rec["theme"], "asset_url": rec["asset_url"], "error": err})
        time.sleep(0.25)

    fail_path = workspace / "stage-b2-download-failures.json"
    if failures:
        write_json(fail_path, failures)
    elif fail_path.is_file():
        fail_path.unlink()
    print(f"Download finished in {time.perf_counter() - t0:.1f}s (failures={len(failures)})", flush=True)


def _build_asr_scoped_view(staged: dict, full_result: dict) -> dict:
    """Build ASR-scoped training view reusing the exact Whisper ASR output (prefix continuity with Stage A.2)."""
    asr_result = full_result["extraction"]["asr"]
    asr_segs = [{**s, "track": "asr"} for s in asr_result["segments"]]
    asr_text = " ".join(s["text"] for s in asr_result["segments"]).strip()
    assembled = format_training_representations("", asr_segs, [])
    textless_reason = None
    if not assembled["has_text"]:
        textless_reason = (
            asr_result.get("filtered_reason") or "no_confident_speech_detected"
            if staged["media"].get("has_audio")
            else "silent_video_without_audio"
        )
    return {
        "experience_id": staged["experience_id"],
        "corpus_kind": "video_ingested",
        "provenance": staged["provenance"],
        "media": staged["media"],
        "extraction": {
            "caption": None,
            "subtitle_source": "none",
            "subtitles": [],
            "asr": asr_result,
            "speech_merge": {
                "primary_source": "asr" if asr_segs else "none",
                "suppressed_asr_count": 0,
                "overlap_ratio": 0.0,
                "segments": asr_segs,
                "text": asr_text or None,
            },
            "ocr": {
                "engine": None,
                "sampled_frames": 0,
                "raw_observations": [],
                "items": [],
                "suppressed_low_confidence": 0,
                "suppressed_duplicate_frames": 0,
                "suppressed_speech_overlap": 0,
                "suppressed_watermark_count": 0,
                "text": None,
            },
        },
        "language": (
            (asr_result.get("detected_language") if asr_result["segments"] else None)
            or (staged["provenance"] or {}).get("language")
        ),
        "status": assembled["status"],
        "has_text": assembled["has_text"],
        "textless_reason": textless_reason,
        "included_channels": assembled["included_channels"],
        "training_text": assembled["training_text"],
        "representations": assembled["representations"],
        "content_sha256": assembled["content_sha256"],
        "accidental_duplicate_of": None,
    }


def extract_stage_b2(
    workspace: Path,
    output_dir: Path,
    theme: str = "",
    shards: int = 1,
    shard_idx: int = 0,
    max_ocr_frames: int = 8,
    ocr_threads: int = 4,
    local_only: bool = True,
    dynamic_queue: bool = False,
    skip_ids: set[str] | None = None,
) -> None:
    audit_doc = read_json(output_dir / "rights-audit.json")
    media_dir = workspace / "stage-b2-media"
    audio_dir = workspace / "stage-b2-audio"
    obs_dir = workspace / "stage-b2-observations"
    for d in (media_dir, audio_dir, obs_dir):
        d.mkdir(mode=0o700, parents=True, exist_ok=True)

    elig = [
        r for r in audit_doc["records"]
        if r["status"] == "eligible" and (not theme or r["theme"] == theme)
    ]
    skip_set = set(skip_ids or ())

    def media_path_for(rec: dict) -> Path:
        ext = Path(urlparse(rec["asset_url"]).path).suffix or ".webm"
        return media_dir / f"{rec['id']}{ext}"

    def has_local_media(rec: dict) -> bool:
        mp = media_path_for(rec)
        return mp.is_file() and mp.stat().st_size == rec["file_size_bytes"]

    def acquire_lock(eid: str) -> Path | None:
        lp = obs_dir / f"{eid}.lock"
        try:
            fd = os.open(str(lp), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"pid={os.getpid()} shard={shard_idx}\n".encode())
            os.close(fd)
            return lp
        except FileExistsError:
            return None

    import torch
    if ocr_threads > 0:
        torch.set_num_threads(ocr_threads)
    ocr_engine = RapidOCREngine(threads=ocr_threads)
    transcriber = WhisperTranscriber(local_files_only=True)

    done_count = 0

    def process_one(rec: dict) -> None:
        nonlocal done_count
        eid = rec["id"]
        out_path = obs_dir / f"{eid}.json"
        if out_path.is_file():
            return
        lock_path = acquire_lock(eid)
        if lock_path is None:
            return
        try:
            if out_path.is_file():
                return
            media_path = media_path_for(rec)
            if not has_local_media(rec):
                if local_only:
                    return
                ok, _ = _download_resilient(rec["asset_url"], media_path, rec["file_size_bytes"], rec["file_sha1"])
                if not ok:
                    return

            t0 = time.perf_counter()
            public_source = {
                "source": "Wikimedia Commons",
                "cohort": rec["cohort"],
                "pool_origin": rec["pool_origin"],
                "theme": rec["theme"],
                "url": rec["asset_url"],
                "license": rec["media_licence"],
                "language": rec["language_evidence"],
                "rights_record_sha256": json_digest(rec),
            }
            try:
                staged = stage_video_item(
                    media_path,
                    experience_id=eid,
                    provenance=public_source,
                    audio_dir=audio_dir,
                    raw_caption=None,
                    external_subtitles_text=None,
                    ocr_engine=ocr_engine,
                    max_ocr_frames=max_ocr_frames,
                    extract_audio=True,
                    extract_subtitles=True,
                )
                full_result = finalize_staged_item(
                    staged,
                    audio_dir=audio_dir,
                    transcriber=transcriber,
                    min_ocr_confidence=0.55,
                )
                asr_scoped = _build_asr_scoped_view(staged, full_result)
            except Exception as exc:
                print(f"[w{shard_idx}] ERROR extracting {eid}: {exc}", flush=True)
                write_json(out_path, {
                    "id": eid,
                    "theme": rec["theme"],
                    "title": rec["title"],
                    "rights_record_sha256": json_digest(rec),
                    "extraction_error": str(exc),
                    "approved_channels": ["asr"],
                    "raw_staged": None,
                    "full_processed": None,
                    "processed": None,
                })
                return
            finally:
                (audio_dir / f"{eid}.wav").unlink(missing_ok=True)

            elapsed = time.perf_counter() - t0
            write_json(out_path, {
                "id": eid,
                "theme": rec["theme"],
                "title": rec["title"],
                "rights_record_sha256": json_digest(rec),
                "pipeline_mode": "full_multichannel_observed_asr_scoped_training",
                "approved_channels": ["asr"],
                "raw_staged": staged,
                "full_processed": full_result,
                "processed": asr_scoped,
            })
            done_count += 1
            asr_txt = asr_scoped["representations"]["concat"] or ""
            n_ocr = len(full_result["extraction"]["ocr"]["items"])
            n_sub = len(full_result["extraction"]["subtitles"])
            print(
                f"[w{shard_idx}] (#{done_count:2d}) {eid} ({rec['theme']}, {rec['duration_s']:.0f}s) "
                f"in {elapsed:.1f}s -> asr={len(asr_txt)}c lang={asr_scoped.get('language')} "
                f"ocr={n_ocr} sub={n_sub} full_ch={full_result['included_channels']}",
                flush=True,
            )
        finally:
            lock_path.unlink(missing_ok=True)

    if dynamic_queue:
        print(f"[w{shard_idx}] Starting dynamic lock-guarded full-pipeline CPU worker...", flush=True)
        while True:
            ready = [
                r for r in elig
                if r["id"] not in skip_set
                and not (obs_dir / f"{r['id']}.json").is_file()
                and not (obs_dir / f"{r['id']}.lock").is_file()
                and (not local_only or has_local_media(r))
            ]
            if not ready:
                break
            ready.sort(key=lambda r: (-(float(r.get("duration_s") or 0.0)), r["id"]))
            # Try claiming the first unlocked longest video
            claimed = False
            for rec in ready:
                if not (obs_dir / f"{rec['id']}.lock").is_file():
                    process_one(rec)
                    claimed = True
                    break
            if not claimed:
                time.sleep(1.0)
        print(f"[w{shard_idx}] Dynamic worker finished ({done_count} extracted).", flush=True)
        return

    pending = [r for r in elig if r["id"] not in skip_set and not (obs_dir / f"{r['id']}.json").is_file()]
    if local_only:
        pending = [r for r in pending if has_local_media(r)]
    pending.sort(key=lambda r: (-(float(r.get("duration_s") or 0.0)), r["id"]))
    if shards > 1:
        pending = [r for idx, r in enumerate(pending) if idx % shards == shard_idx]

    print(
        f"[shard {shard_idx}/{shards}] Full pipeline extraction (ASR + RapidOCR + Subtitles + Temporal + Dedup) "
        f"for {len(pending)} Stage B.2 videos...",
        flush=True,
    )
    for rec in pending:
        process_one(rec)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=("audit", "download", "extract"))
    parser.add_argument("--theme", default="", choices=("", "food", "scitech"))
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--dynamic-queue", action="store_true")
    parser.add_argument("--skip-ids", default="")
    parser.add_argument("--max-ocr-frames", type=int, default=8)
    parser.add_argument("--ocr-threads", type=int, default=4)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--workspace", type=Path, default=Path(".local/open-video"))
    parser.add_argument("--output", type=Path, default=Path("results/open-video/stage-b2"))
    args = parser.parse_args()

    if args.cmd == "audit":
        audit_stage_b2(args.workspace, args.output)
    elif args.cmd == "download":
        download_stage_b2(args.workspace, args.output, theme=args.theme)
    else:
        skip = {s.strip() for s in args.skip_ids.split(",") if s.strip()}
        extract_stage_b2(
            args.workspace,
            args.output,
            theme=args.theme,
            shards=args.shards,
            shard_idx=args.shard_idx,
            max_ocr_frames=args.max_ocr_frames,
            ocr_threads=args.ocr_threads,
            local_only=not args.allow_download,
            dynamic_queue=args.dynamic_queue,
            skip_ids=skip,
        )


if __name__ == "__main__":
    main()
