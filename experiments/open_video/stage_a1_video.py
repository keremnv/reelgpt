"""Audit, download, extract and build the expanded Stage A.1 open-video corpus."""

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from urllib.parse import urljoin, urlparse
import urllib.request

from experiments.gemma.e01.prepare import MODEL_HASHES, encode_window, verify_metadata
from experiments.gemma.e02.build_matrix import ARMS, assemble
from experiments.gemma.validate import json_digest, read_json
from experiments.longitudinal.acquire_wikimedia import USER_AGENT
from experiments.open_video.audit import CHANNELS, COMMONS, licence_tier, plain
from experiments.open_video.ingest import (
    VALIDATED_L4_MAX_TOKENS, allowed_ocr, file_sha1, format_record, segment_ordered_units,
)
from reelgpt.ingest import (
    RapidOCREngine, WhisperTranscriber, finalize_staged_item, flag_accidental_duplicates,
    normalize_for_match, sha256_text, stage_video_item,
)
from reelgpt.run import digest, write_json

REVIEW = Path(__file__).with_name("stage_a1_video_review.json")
STAGE_A_CORPUS = Path("results/open-video/corpus.json")
STAGE_A_SELECTION = Path("results/open-video/selection.json")
STAGE_A_COMMONS = Path("results/open-video/commons-audit.json")
STAGE_A_SUPP = Path("results/open-video/commons-supplement-audit.json")
STAGE_A1_SEED = "reelgpt-open-video-stage-a1-2026-12-10-v1"
TARGET_TOTAL_TEXT_BEARING = 70
MAX_PER_CREATOR_EXPANSION = 3


def load_raw_pools(workspace: Path) -> dict[int, dict]:
    by_pid = {}
    for fn in (
        "stage-a1-commons-reviewed-pool.json",
        "stage-a1-commons-reviewed-pool2.json",
        "stage-a1-commons-reviewed-pool3.json",
    ):
        p = workspace / fn
        if p.is_file():
            for row in read_json(p):
                by_pid[int(row["page"]["pageid"])] = row
    return by_pid


def audit_expansion(workspace: Path, output_dir: Path) -> tuple[dict, dict]:
    review = read_json(REVIEW)
    pools = load_raw_pools(workspace)

    decisions = {}
    for pid_s, vals in review["eligible"].items():
        decisions[int(pid_s)] = ("eligible", vals[0], vals[1], vals[2], vals[3])
    for status in ("provisional", "held"):
        for pids_str, reason in review[status]:
            for pid_s in pids_str.split():
                decisions[int(pid_s)] = (status, None, [], None, reason)

    records = []
    for idx, pid in enumerate(sorted(decisions), 1):
        status, category, channels, language, reason = decisions[pid]
        if pid not in pools:
            raise ValueError(f"Reviewed pageid {pid} missing from raw Commons pools")
        cand = pools[pid]
        page = cand["page"]
        vi = page["videoinfo"][0]
        rev = page["revisions"][0]
        metadata = {k: str(v.get("value", "")) for k, v in vi.get("extmetadata", {}).items()}
        markup = rev["slots"]["main"]["content"]
        eid = f"wm-a1-{idx:02d}-{vi['sha1'][:12]}"

        lic_short = metadata.get("LicenseShortName", "")
        lic_url = metadata.get("LicenseUrl", "")
        if lic_short == "Public domain" and not lic_url:
            lic_url = "https://creativecommons.org/publicdomain/mark/1.0/"
        if lic_short == "CC0" and not lic_url:
            lic_url = "https://creativecommons.org/publicdomain/zero/1.0/"
        if status == "eligible" and (not lic_url or not channels):
            raise ValueError(f"Eligible expansion record lacks licence URL or channels: {eid}")

        source_line = re.search(r"(?im)^\|\s*source\s*=\s*([^\n]+)", markup)
        review_lines = [line.strip() for line in markup.splitlines()
                        if ("review" in line.lower() and "{{" in line)]
        records.append({
            "id": eid,
            "source": "Wikimedia Commons",
            "cohort": "stage_a1_expansion",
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
            "category": category,
            "channels": {
                ch: "private_training_candidate" if ch in channels else "excluded_or_absent"
                for ch in CHANNELS
            },
            "language_evidence": language,
        })

    expansion_audit = {
        "date": review["date"],
        "purpose": review["purpose"],
        "technical_bounds": review["technical_bounds"],
        "status_counts": dict(Counter(r["status"] for r in records)),
        "records": records,
    }

    # Reassess the 25 previously excluded Stage A eligible candidates.
    sel = read_json(STAGE_A_SELECTION)
    ca_by_id = {r["id"]: r for r in read_json(STAGE_A_COMMONS)["records"]}
    csa_by_id = {r["id"]: r for r in read_json(STAGE_A_SUPP)["records"]}
    caps = read_json(workspace / "creator-captions.json")
    seen_cap_norm = {}
    reassessed = []
    for r in sel["candidate_pool"]:
        if r["selection"] == "selected":
            continue
        eid = r["id"]
        src = ca_by_id.get(eid) or csa_by_id.get(eid)
        cap = caps.get(eid, "")
        norm_cap = normalize_for_match(cap) if cap else ""
        dup_of = seen_cap_norm.get(norm_cap) if norm_cap else None
        if norm_cap and not dup_of:
            seen_cap_norm[norm_cap] = eid
        reassessment = "excluded_exact_caption_duplicate" if dup_of else "recoverable_eligible"
        reassessed.append({
            "id": eid,
            "cohort": r["cohort"],
            "previous_exclusion_reason": r["selection"],
            "category": r["category"],
            "language": r["language"],
            "licence": r["licence"],
            "owner": r["owner"],
            "channels": r["channels"],
            "duration_s": src.get("duration_s") or src.get("archived_duration_s"),
            "duplicate_caption_of": dup_of,
            "reassessment": reassessment,
        })
    reassessment_report = {
        "date": review["date"],
        "previous_excluded_eligible_count": len(reassessed),
        "status_counts": dict(Counter(r["reassessment"] for r in reassessed)),
        "records": reassessed,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "commons-expansion-audit.json", expansion_audit)
    write_json(output_dir / "existing-reassessment.json", reassessment_report)
    print("Audited expansion:", expansion_audit["status_counts"])
    print("Reassessed Stage A excluded eligible:", reassessment_report["status_counts"])
    return expansion_audit, reassessment_report


def download_verified(asset_url: str, path: Path, size_bytes: int, expected_sha1: str) -> None:
    if path.is_file() and path.stat().st_size == size_bytes and file_sha1(path) == expected_sha1:
        return
    part = path.with_suffix(path.suffix + ".part")
    for attempt in range(1, 5):
        req = urllib.request.Request(asset_url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=180) as src, part.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            if part.stat().st_size != size_bytes or file_sha1(part) != expected_sha1:
                raise ValueError(f"Checksum/size mismatch downloading {path.name}")
            part.replace(path)
            return
        except Exception as err:
            part.unlink(missing_ok=True)
            if attempt == 4:
                raise
            wait_s = 2 ** attempt
            print(f"  retry {attempt} for {path.name} after error ({err}); sleeping {wait_s}s", flush=True)
            time.sleep(wait_s)


def stage_a1_ocr_filter(eid: str, text: str) -> bool:
    if eid.startswith("wm-a1-"):
        # Verified worldwide PD c. 1922 French silent documentary Fabrication des gaufrettes:
        # retain original French silent intertitles; exclude modern archive/platform marks.
        norm = " ".join(text.casefold().split())
        return len(norm) >= 3 and not any(
            m in norm for m in ("youtube", "archive.org", "creativecommons", "cnc", "gaumont", "pathe", "http")
        )
    return allowed_ocr(eid, text)


def extract_expansion(workspace: Path, archive_root: Path, output_dir: Path) -> None:
    expansion_audit = read_json(output_dir / "commons-expansion-audit.json")
    reassessment = read_json(output_dir / "existing-reassessment.json")
    ca_by_id = {r["id"]: r for r in read_json(STAGE_A_COMMONS)["records"]}
    csa_by_id = {r["id"]: r for r in read_json(STAGE_A_SUPP)["records"]}
    hist_sources = {r["experience_id"]: r for r in read_json(archive_root / "sources.json")}
    caps = read_json(workspace / "creator-captions.json")

    media_dir = workspace / "stage-a1-media"
    audio_dir = workspace / "stage-a1-audio"
    obs_dir = workspace / "stage-a1-observations"
    for d in (media_dir, audio_dir, obs_dir):
        d.mkdir(mode=0o700, parents=True, exist_ok=True)

    # Assemble all candidates to extract: 46 new eligible + 23 recoverable Stage A excluded eligible
    work_items = []
    for r in expansion_audit["records"]:
        if r["status"] != "eligible":
            continue
        channels = [k for k, v in r["channels"].items() if v == "private_training_candidate"]
        work_items.append({
            "id": r["id"], "cohort": r["cohort"], "asset_url": r["asset_url"],
            "size_bytes": r["file_size_bytes"], "sha1": r["file_sha1"], "sha256": None,
            "channels": channels, "caption": None, "local_existing": None,
        })
    for r in reassessment["records"]:
        if r["reassessment"] != "recoverable_eligible":
            continue
        eid = r["id"]
        if eid in ca_by_id:
            src = ca_by_id[eid]
            local_path = archive_root / hist_sources[eid]["local_path"]
            work_items.append({
                "id": eid, "cohort": "historical", "asset_url": src["asset_url"],
                "size_bytes": src["file_size_bytes"], "sha1": src["file_sha1"], "sha256": src["file_sha256"],
                "channels": r["channels"], "caption": caps.get(eid), "local_existing": local_path,
            })
        else:
            src = csa_by_id[eid]
            work_items.append({
                "id": eid, "cohort": "supplementary", "asset_url": src["asset_url"],
                "size_bytes": src["file_size_bytes"], "sha1": src["file_sha1"], "sha256": None,
                "channels": r["channels"], "caption": None, "local_existing": None,
            })

    print(f"Extracting {len(work_items)} Stage A.1 eligible video candidates...", flush=True)
    ocr_engine = None
    transcriber = None
    audit_by_id = {r["id"]: r for r in expansion_audit["records"]}
    audit_by_id.update(ca_by_id)
    audit_by_id.update(csa_by_id)

    for i, item in enumerate(work_items, 1):
        eid = item["id"]
        out_path = obs_dir / f"{eid}.json"
        if out_path.is_file():
            print(f"[{i:2d}/{len(work_items)}] cached: {eid}", flush=True)
            continue
        channels = set(item["channels"])
        if "asr" in channels and transcriber is None:
            transcriber = WhisperTranscriber(local_files_only=True)
        if "ocr" in channels and ocr_engine is None:
            ocr_engine = RapidOCREngine(threads=2)
        ext = Path(urlparse(item["asset_url"]).path).suffix or ".webm"
        if item["local_existing"] and item["local_existing"].is_file():
            media_path = item["local_existing"]
            if digest(media_path) != item["sha256"]:
                raise ValueError(f"Historical media checksum mismatch: {eid}")
        else:
            media_path = media_dir / f"{eid}{ext}"
            print(f"[{i:2d}/{len(work_items)}] downloading {eid} ({item['size_bytes']/1024**2:.1f} MiB)...", flush=True)
            download_verified(item["asset_url"], media_path, item["size_bytes"], item["sha1"])
            time.sleep(0.35)

        t0 = time.perf_counter()
        rights_rec = audit_by_id[eid]
        public_source = {
            "source": "Wikimedia Commons",
            "cohort": item["cohort"],
            "url": item["asset_url"],
            "language": rights_rec.get("language_evidence"),
            "rights_record_sha256": json_digest(rights_rec),
        }
        try:
            staged = stage_video_item(
                media_path,
                experience_id=eid,
                provenance=public_source,
                audio_dir=audio_dir,
                raw_caption=item["caption"] if "caption" in channels else None,
                external_subtitles_text=None,
                ocr_engine=ocr_engine if "ocr" in channels else None,
                max_ocr_frames=8,
                extract_audio="asr" in channels,
                extract_subtitles=False,
            )
            scoped = dict(staged)
            if "caption" not in channels:
                scoped["raw_caption"] = scoped["caption"] = None
            if "asr" not in channels:
                scoped["audio_file"] = None
            if "subtitles" not in channels:
                scoped["subtitle_source"], scoped["subtitles"] = "none", []
            scoped["raw_ocr"] = [
                o for o in scoped["raw_ocr"]
                if "ocr" in channels and stage_a1_ocr_filter(eid, o["text"])
            ]
            result = finalize_staged_item(
                scoped, audio_dir=audio_dir, transcriber=transcriber if "asr" in channels else None,
            )
            if "asr" not in channels:
                result["extraction"]["asr"]["filtered_reason"] = "outside_rights_scope"
        finally:
            (audio_dir / f"{eid}.wav").unlink(missing_ok=True)
        elapsed = time.perf_counter() - t0
        write_json(out_path, {
            "id": eid,
            "title": rights_rec["title"],
            "rights_record_sha256": json_digest(rights_rec),
            "approved_channels": sorted(channels),
            "raw_staged": staged,
            "processed": result,
        })
        concat_txt = result["representations"]["concat"] or ""
        print(
            f"[{i:2d}/{len(work_items)}] extracted {eid} ({','.join(sorted(channels))}) in {elapsed:.1f}s -> "
            f"{len(concat_txt)} chars, has_text={result['has_text']}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=("audit", "extract"))
    parser.add_argument("--workspace", type=Path, default=Path(".local/open-video"))
    parser.add_argument("--archive", type=Path, default=Path(".local/overnight-media"))
    parser.add_argument("--output", type=Path, default=Path("results/open-video/stage-a1"))
    args = parser.parse_args()
    if args.cmd == "audit":
        audit_expansion(args.workspace, args.output)
    else:
        extract_expansion(args.workspace, args.archive, args.output)


if __name__ == "__main__":
    main()
