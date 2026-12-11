"""Audit, download and CPU-extract Stage A.2 Food/cooking and Science/tech Wikimedia Commons videos."""

import argparse
from collections import Counter
from pathlib import Path
import re
import time
from urllib.parse import urljoin, urlparse

from experiments.gemma.validate import json_digest, read_json
from experiments.open_video.audit import CHANNELS, COMMONS, plain
from experiments.open_video.stage_a1_video import download_verified
from reelgpt.ingest import WhisperTranscriber, finalize_staged_item, stage_video_item
from reelgpt.run import write_json

REVIEW = Path(__file__).with_name("stage_a2_review.json")
REVIEW_BATCH2 = Path(__file__).with_name("stage_a2_review_batch2.json")


def load_pools(workspace: Path) -> dict[int, dict]:
    by_pid = {}
    for fn in (
        "stage-a2-scitech-pool.json",
        "stage-a2-food-pool.json",
        "stage-a2-food-pool-extra.json",
        "stage-a2-food-pool-extra2.json",
        "stage-a2-scitech-pool-extra.json",
    ):
        p = workspace / fn
        if p.is_file():
            for row in read_json(p):
                by_pid[int(row["page"]["pageid"])] = row
    return by_pid


def _build_records(decisions: dict, pools: dict, prefix: str, cohort: str) -> list[dict]:
    records = []
    for idx, pid in enumerate(sorted(decisions), 1):
        status, theme, channels, language, reason = decisions[pid]
        if pid not in pools:
            raise ValueError(f"Reviewed pageid {pid} missing from Stage A.2 raw Commons pools")
        cand = pools[pid]
        page = cand["page"]
        vi = page["videoinfo"][0]
        rev = page["revisions"][0]
        metadata = {k: str(v.get("value", "")) for k, v in vi.get("extmetadata", {}).items()}
        slot = rev["slots"]["main"]
        markup = slot.get("content") or slot.get("*", "")
        eid = f"{prefix}-{theme or 'rev'}-{idx:02d}-{vi['sha1'][:10]}"

        lic_short = metadata.get("LicenseShortName", "")
        lic_url = metadata.get("LicenseUrl", "")
        if lic_short == "Public domain" and not lic_url:
            lic_url = "https://creativecommons.org/publicdomain/mark/1.0/"
        if lic_short == "CC0" and not lic_url:
            lic_url = "https://creativecommons.org/publicdomain/zero/1.0/"
        if status == "eligible" and (not lic_url or not channels):
            raise ValueError(f"Eligible Stage A.2 record lacks licence URL or channels: {eid}")

        source_line = re.search(r"(?im)^\|\s*source\s*=\s*([^\n]+)", markup)
        review_lines = [line.strip() for line in markup.splitlines()
                        if ("review" in line.lower() and "{{" in line)]
        records.append({
            "id": eid,
            "source": "Wikimedia Commons",
            "cohort": cohort,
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
        })
    return records


def audit_stage_a2(workspace: Path, output_dir: Path) -> dict:
    review = read_json(REVIEW)
    pools = load_pools(workspace)

    dec1 = {}
    for pid_s, vals in review["eligible_new"].items():
        dec1[int(pid_s)] = ("eligible", vals[0], vals[1], vals[2], vals[3])
    for status in ("provisional", "held"):
        for pids_str, reason in review[status]:
            for pid_s in pids_str.split():
                dec1[int(pid_s)] = (status, None, [], None, reason)
    records = _build_records(dec1, pools, "wm-a2", "stage_a2_thematic_batch1")

    reused = {k: list(v) for k, v in review["reused_existing_eligible"].items()}
    if REVIEW_BATCH2.is_file():
        r2 = read_json(REVIEW_BATCH2)
        dec2 = {}
        for pid_s, vals in r2["eligible_batch2"].items():
            pid = int(pid_s)
            if pid in dec1:
                raise ValueError(f"Duplicate pageid {pid} across Stage A.2 batch 1 and batch 2")
            dec2[pid] = ("eligible", vals[0], vals[1], vals[2], vals[3])
        for status in ("provisional", "held"):
            for pids_str, reason in r2[status]:
                for pid_s in pids_str.split():
                    pid = int(pid_s)
                    if pid not in dec1:
                        dec2[pid] = (status, None, [], None, reason)
        records.extend(_build_records(dec2, pools, "wm-a2b", "stage_a2_thematic_batch2"))
        for theme, eids in r2.get("reused_existing_eligible_additional", {}).items():
            for eid in eids:
                if eid not in reused.setdefault(theme, []):
                    reused[theme].append(eid)

    audit_doc = {
        "date": review["date"],
        "purpose": review["purpose"],
        "technical_bounds": review["technical_bounds"],
        "reused_existing_eligible": reused,
        "status_counts": dict(Counter(r["status"] for r in records)),
        "eligible_by_theme": dict(Counter(r["theme"] for r in records if r["status"] == "eligible")),
        "eligible_by_cohort": dict(Counter(r["cohort"] for r in records if r["status"] == "eligible")),
        "records": records,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "rights-audit.json", audit_doc)
    print(
        "Audited Stage A.2:",
        audit_doc["status_counts"],
        "by theme:", audit_doc["eligible_by_theme"],
        "reused:", {k: len(v) for k, v in reused.items()},
    )
    return audit_doc


def _download_resilient(url: str, media_path: Path, size: int, sha1: str, retries: int = 6) -> bool:
    for attempt in range(1, retries + 1):
        try:
            download_verified(url, media_path, size, sha1)
            return True
        except Exception as exc:
            wait = min(60, 4 * attempt)
            print(f"  [attempt {attempt}/{retries}] download failed for {media_path.name}: {exc}; sleeping {wait}s", flush=True)
            time.sleep(wait)
    print(f"  WARNING: skipping {media_path.name} after {retries} download failures", flush=True)
    return False


def download_only(workspace: Path, output_dir: Path, prefix: str = "") -> None:
    audit_doc = read_json(output_dir / "rights-audit.json")
    media_dir = workspace / "stage-a2-media"
    media_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    elig = [
        r for r in audit_doc["records"]
        if r["status"] == "eligible" and (not prefix or r["id"].startswith(prefix))
    ]
    missing = []
    for rec in elig:
        ext = Path(urlparse(rec["asset_url"]).path).suffix or ".webm"
        media_path = media_dir / f"{rec['id']}{ext}"
        if not (media_path.is_file() and media_path.stat().st_size == rec["file_size_bytes"]):
            missing.append((rec, media_path))
    print(f"Pre-downloading {len(missing)} missing media files (out of {len(elig)} matching prefix={prefix!r})...", flush=True)
    for i, (rec, media_path) in enumerate(missing, 1):
        print(f"[{i:2d}/{len(missing)}] downloading {rec['id']} ({rec['theme']}, {rec['file_size_bytes']/1024**2:.1f} MiB)...", flush=True)
        _download_resilient(rec["asset_url"], media_path, rec["file_size_bytes"], rec["file_sha1"])
        time.sleep(0.3)
    print("Pre-download complete!", flush=True)


def extract_stage_a2(workspace: Path, output_dir: Path, prefix: str = "", local_only: bool = False) -> None:
    audit_doc = read_json(output_dir / "rights-audit.json")
    media_dir = workspace / "stage-a2-media"
    audio_dir = workspace / "stage-a2-audio"
    obs_dir = workspace / "stage-a2-observations"
    for d in (media_dir, audio_dir, obs_dir):
        d.mkdir(mode=0o700, parents=True, exist_ok=True)

    elig = [
        r for r in audit_doc["records"]
        if r["status"] == "eligible" and (not prefix or r["id"].startswith(prefix))
    ]
    # Process already-downloaded local files first so CPU Whisper never blocks on downloads.
    def has_local_media(rec: dict) -> bool:
        ext = Path(urlparse(rec["asset_url"]).path).suffix or ".webm"
        mp = media_dir / f"{rec['id']}{ext}"
        return mp.is_file() and mp.stat().st_size == rec["file_size_bytes"]

    pending = [r for r in elig if not (obs_dir / f"{r['id']}.json").is_file()]
    pending.sort(key=lambda r: (0 if has_local_media(r) else 1, r["id"]))
    if local_only:
        pending = [r for r in pending if has_local_media(r)]
    print(
        f"Extracting {len(pending)} remaining Stage A.2 videos "
        f"({len(elig) - len(pending)} already cached, prefix={prefix!r}, local_only={local_only})...",
        flush=True,
    )
    transcriber = None

    for i, rec in enumerate(pending, 1):
        eid = rec["id"]
        out_path = obs_dir / f"{eid}.json"
        if out_path.is_file():
            continue
        ext = Path(urlparse(rec["asset_url"]).path).suffix or ".webm"
        media_path = media_dir / f"{eid}{ext}"
        if not has_local_media(rec):
            if local_only:
                continue
            print(f"[{i:2d}/{len(pending)}] downloading {eid} ({rec['theme']}, {rec['file_size_bytes']/1024**2:.1f} MiB, {rec['duration_s']:.0f}s)...", flush=True)
            if not _download_resilient(rec["asset_url"], media_path, rec["file_size_bytes"], rec["file_sha1"]):
                continue
            time.sleep(0.2)
        if transcriber is None:
            transcriber = WhisperTranscriber(local_files_only=True)

        t0 = time.perf_counter()
        public_source = {
            "source": "Wikimedia Commons",
            "cohort": rec["cohort"],
            "theme": rec["theme"],
            "url": rec["asset_url"],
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
                ocr_engine=None,
                max_ocr_frames=0,
                extract_audio=True,
                extract_subtitles=False,
            )
            scoped = dict(staged)
            scoped["raw_caption"] = scoped["caption"] = None
            scoped["subtitle_source"], scoped["subtitles"] = "none", []
            scoped["raw_ocr"] = []
            result = finalize_staged_item(scoped, audio_dir=audio_dir, transcriber=transcriber)
        finally:
            (audio_dir / f"{eid}.wav").unlink(missing_ok=True)
        elapsed = time.perf_counter() - t0
        write_json(out_path, {
            "id": eid,
            "theme": rec["theme"],
            "title": rec["title"],
            "rights_record_sha256": json_digest(rec),
            "approved_channels": ["asr"],
            "raw_staged": staged,
            "processed": result,
        })
        concat_txt = result["representations"]["concat"] or ""
        print(
            f"[{i:2d}/{len(pending)}] extracted {eid} ({rec['theme']}) in {elapsed:.1f}s -> "
            f"{len(concat_txt)} chars, has_text={result['has_text']}, lang={result.get('language')}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=("audit", "download-batch2", "download-missing", "extract"))
    parser.add_argument("--prefix", default="")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--workspace", type=Path, default=Path(".local/open-video"))
    parser.add_argument("--output", type=Path, default=Path("results/open-video/stage-a2"))
    args = parser.parse_args()
    if args.cmd == "audit":
        audit_stage_a2(args.workspace, args.output)
    elif args.cmd == "download-batch2":
        download_only(args.workspace, args.output, prefix=args.prefix or "wm-a2b")
    elif args.cmd == "download-missing":
        download_only(args.workspace, args.output, prefix=args.prefix)
    else:
        extract_stage_a2(args.workspace, args.output, prefix=args.prefix, local_only=args.local_only)


if __name__ == "__main__":
    main()
