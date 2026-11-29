"""Acquire openly licensed, creator-download-enabled short videos from PeerTube via SepiaSearch & origin APIs."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

USER_AGENT = "ReelGPT-Research/0.3 (non-commercial ML research; https://github.com/keremnv/reelgpt)"
SEPIA_URL = "https://sepiasearch.org/api/v1/search/videos"

# Documented PeerTube licence IDs: 1=Attribution (CC BY), 2=Attribution-ShareAlike (CC BY-SA), 7=Public Domain Dedication (CC0)
ALLOWED_LICENCE_IDS = {1, 2, 7}

SEARCH_QUERIES: list[tuple[str, dict[str, Any]]] = [
    ("en_popular", {"languageOneOf": "en", "sort": "-views"}),
    ("en_talk_vlog", {"languageOneOf": "en", "search": "vlog OR review OR opinion OR story", "sort": "-views"}),
    ("en_tutorial_tech", {"languageOneOf": "en", "search": "tutorial OR tips OR demo OR linux OR code", "sort": "-views"}),
    ("en_cooking_diy", {"languageOneOf": "en", "search": "cooking OR recipe OR coffee OR diy OR garden", "sort": "-views"}),
    ("en_comedy_music", {"languageOneOf": "en", "search": "funny OR joke OR comedy OR guitar OR music", "sort": "-views"}),
    ("multilingual_fr", {"languageOneOf": "fr", "sort": "-views"}),
    ("multilingual_de", {"languageOneOf": "de", "sort": "-views"}),
    ("multilingual_es", {"languageOneOf": "es", "sort": "-views"}),
]


def get_json(url: str, timeout: int = 20) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def download_file(url: str, dest: Path, max_bytes: int, timeout: int = 60) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest.stat().st_size
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    written = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise ValueError(f"Exceeded max_bytes ({max_bytes})")
                out.write(chunk)
        tmp.replace(dest)
        return written
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def pick_downloadable_file(detail: dict[str, Any], max_bytes: int) -> dict[str, Any] | None:
    """Respect creator downloadEnabled flag strictly and pick the smallest clean MP4 file."""
    if not detail.get("downloadEnabled"):
        return None
    lic = detail.get("licence") or {}
    if lic.get("id") not in ALLOWED_LICENCE_IDS:
        return None
    candidates: list[dict[str, Any]] = []
    for f in detail.get("files") or []:
        if f.get("fileDownloadUrl"):
            candidates.append(f)
    for pl in detail.get("streamingPlaylists") or []:
        for f in pl.get("files") or []:
            if f.get("fileDownloadUrl"):
                candidates.append(f)
    # Prefer 360p/480p mp4 under max_bytes so we keep downloads lightweight & OCR-legible.
    valid = [f for f in candidates if 0 < int(f.get("size") or 0) <= max_bytes]
    if not valid:
        return None
    valid.sort(key=lambda f: (abs(int((f.get("resolution") or {}).get("id") or 360) - 360), int(f.get("size") or 0)))
    return valid[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--target", type=int, default=65, help="Target downloaded PeerTube clips")
    parser.add_argument("--min-duration", type=int, default=8)
    parser.add_argument("--max-duration", type=int, default=90)
    parser.add_argument("--max-bytes", type=int, default=12_000_000)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    videos_dir = args.output_dir / "videos"
    subs_dir = args.output_dir / "subtitles"
    videos_dir.mkdir(exist_ok=True)
    subs_dir.mkdir(exist_ok=True)

    discovered: list[tuple[str, dict[str, Any]]] = []
    seen_uuids: set[str] = set()
    query_totals: dict[str, int] = {}

    for bucket, qparams in SEARCH_QUERIES:
        for start in (0, 30):
            params: list[tuple[str, str]] = [
                ("count", "30"),
                ("start", str(start)),
                ("durationMin", str(args.min_duration)),
                ("durationMax", str(args.max_duration)),
                ("licenceOneOf", "1"),
                ("licenceOneOf", "2"),
                ("licenceOneOf", "7"),
                ("nsfw", "false"),
            ]
            for k, v in qparams.items():
                params.append((k, str(v)))
            url = SEPIA_URL + "?" + urllib.parse.urlencode(params)
            try:
                data = get_json(url)
            except Exception as err:
                print(f"Search warning ({bucket}, start={start}): {err}", flush=True)
                break
            if start == 0:
                query_totals[bucket] = int(data.get("total") or 0)
            rows = data.get("data") or []
            if not rows:
                break
            for item in rows:
                uuid = item.get("uuid")
                host = (item.get("account") or {}).get("host")
                if not uuid or not host or uuid in seen_uuids:
                    continue
                seen_uuids.add(uuid)
                discovered.append((bucket, item))
            time.sleep(0.2)

    print(f"PeerTube SepiaSearch totals: {query_totals} | unique candidates={len(discovered)}", flush=True)

    # Interleave buckets & enforce creator diversity (max 4 videos per channel) so corpus isn't one channel.
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    for b, item in discovered:
        by_bucket.setdefault(b, []).append(item)

    ordered: list[tuple[str, dict[str, Any]]] = []
    bnames = list(by_bucket.keys())
    while any(by_bucket.values()):
        for b in bnames:
            if by_bucket[b]:
                ordered.append((b, by_bucket[b].pop(0)))

    sources: list[dict[str, Any]] = []
    channel_counts: dict[str, int] = {}
    stats = {
        "checked": 0,
        "download_disabled_skipped": 0,
        "license_or_size_skipped": 0,
        "network_errors": 0,
        "downloaded": 0,
        "with_creator_captions": 0,
    }

    for bucket, item in ordered:
        if len(sources) >= args.target:
            break
        host = (item.get("account") or {}).get("host")
        uuid = item["uuid"]
        chan_key = f"{host}:{(item.get('channel') or {}).get('name', 'unknown')}"
        if channel_counts.get(chan_key, 0) >= 3:
            continue
        stats["checked"] += 1
        try:
            detail = get_json(f"https://{host}/api/v1/videos/{uuid}", timeout=15)
        except Exception:
            stats["network_errors"] += 1
            continue

        if not detail.get("downloadEnabled"):
            stats["download_disabled_skipped"] += 1
            continue
        chosen = pick_downloadable_file(detail, args.max_bytes)
        if chosen is None:
            stats["license_or_size_skipped"] += 1
            continue

        slug = hashlib.sha256(f"{host}:{uuid}".encode()).hexdigest()[:12]
        exp_id = f"pt-{len(sources)+1:03d}-{slug}"
        dl_url = chosen["fileDownloadUrl"]
        ext = Path(urllib.parse.urlparse(dl_url).path).suffix or ".mp4"
        local_video = videos_dir / f"{exp_id}{ext}"
        try:
            size_written = download_file(dl_url, local_video, max_bytes=args.max_bytes, timeout=60)
        except Exception:
            stats["network_errors"] += 1
            continue

        # Check documented PeerTube captions endpoint.
        subtitle_rel = None
        caption_lang = None
        try:
            caps_resp = get_json(f"https://{host}/api/v1/videos/{uuid}/captions", timeout=12)
            caps_list = caps_resp.get("data") or []
            if caps_list:
                # Prefer matching video language, else English, else first available.
                vlang = (detail.get("language") or {}).get("id")
                chosen_cap = next((c for c in caps_list if (c.get("language") or {}).get("id") == vlang), None)
                if chosen_cap is None:
                    chosen_cap = next((c for c in caps_list if (c.get("language") or {}).get("id") == "en"), caps_list[0])
                cpath = chosen_cap.get("captionPath")
                if cpath:
                    cap_url = cpath if cpath.startswith("http") else f"https://{host}{cpath}"
                    vtt_text = get_text(cap_url, timeout=15)
                    if vtt_text.strip():
                        sub_path = subs_dir / f"{exp_id}.vtt"
                        sub_path.write_text(vtt_text, encoding="utf-8")
                        subtitle_rel = str(sub_path.relative_to(args.output_dir))
                        caption_lang = (chosen_cap.get("language") or {}).get("id")
                        stats["with_creator_captions"] += 1
        except Exception:
            pass

        title = (detail.get("name") or "").strip()
        desc = (detail.get("description") or "").strip()
        raw_caption = f"{title}\n{desc}" if (title and desc and desc != title) else (title or desc)
        channel_counts[chan_key] = channel_counts.get(chan_key, 0) + 1
        stats["downloaded"] += 1

        sources.append({
            "experience_id": exp_id,
            "local_path": str(local_video.relative_to(args.output_dir)),
            "subtitle_path": subtitle_rel,
            "raw_caption": raw_caption,
            "provenance": {
                "source": "PeerTube",
                "instance": host,
                "uuid": uuid,
                "url": detail.get("url") or f"https://{host}/w/{detail.get('shortUUID') or uuid}",
                "download_enabled": True,
                "resolution": (chosen.get("resolution") or {}).get("label"),
                "downloaded_bytes": size_written,
                "duration_s": detail.get("duration"),
                "bucket": bucket,
                "license": (detail.get("licence") or {}).get("label"),
                "license_id": (detail.get("licence") or {}).get("id"),
                "channel": (detail.get("channel") or {}).get("displayName") or (detail.get("channel") or {}).get("name"),
                "account": (detail.get("account") or {}).get("displayName") or (detail.get("account") or {}).get("name"),
                "published_at": detail.get("publishedAt"),
                "language": caption_lang or (detail.get("language") or {}).get("id"),
                "tags": detail.get("tags") or [],
            },
        })
        if len(sources) % 10 == 0 or len(sources) == args.target:
            mb = sum((args.output_dir / s["local_path"]).stat().st_size for s in sources) / 1e6
            print(f"  Downloaded {len(sources)}/{args.target} PeerTube videos ({mb:.1f} MB, caps={stats['with_creator_captions']}, dl_disabled={stats['download_disabled_skipped']})", flush=True)
        time.sleep(0.15)

    out_manifest = args.output_dir / "sources.json"
    out_manifest.write_text(json.dumps(sources, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    feasibility = {
        "api": SEPIA_URL,
        "query_totals": query_totals,
        "unique_candidates_scanned": len(discovered),
        "unique_instances": len({s["provenance"]["instance"] for s in sources}),
        "unique_channels": len(channel_counts),
        "stats": stats,
    }
    (args.output_dir / "feasibility.json").write_text(json.dumps(feasibility, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("PeerTube feasibility summary:", json.dumps(feasibility), flush=True)


if __name__ == "__main__":
    main()
