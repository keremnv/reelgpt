"""Acquire a diverse pool of rights-cleared short-form videos from Wikimedia Commons."""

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

USER_AGENT = "ReelGPT-Research/0.2 (non-commercial ML research; https://github.com/keremnv/reelgpt)"
API_URL = "https://commons.wikimedia.org/w/api.php"

ALLOWED_LICENSE_PREFIXES = (
    "CC0",
    "CC BY",
    "CC-BY",
    "Public domain",
    "PD",
)

SEARCH_BUCKETS: list[tuple[str, str]] = [
    ("cooking", "filetype:video cooking OR recipe OR kitchen OR coffee OR tea"),
    ("tutorials", "filetype:video tutorial OR howto OR demonstration OR workshop"),
    ("interviews", "filetype:video interview OR vlog OR speech OR talking"),
    ("science", "filetype:video experiment OR physics OR chemistry OR biology OR lab"),
    ("sports", "filetype:video skateboard OR cycling OR basketball OR dance OR parkour"),
    ("street", "filetype:video street OR market OR city OR train OR subway"),
    ("music", "filetype:video guitar OR piano OR singing OR concert OR busker"),
    ("nature_animals", "filetype:video cat OR dog OR bird OR ocean OR rain"),
    ("multilingual_es", "filetype:video español OR entrevista OR cocina OR ciudad"),
    ("multilingual_fr", "filetype:video français OR cuisine OR entretien OR musique"),
    ("multilingual_de", "filetype:video deutsch OR erklärung OR musik OR straße"),
    ("multilingual_tr_ja", "filetype:video türkçe OR istanbul OR tokyo OR kyoto"),
    ("text_slides_sign", "filetype:video subtitles OR presentation OR whiteboard OR sign"),
    ("silent_timelapse", "filetype:video timelapse OR animation OR silent"),
]


def get_json(params: dict[str, str]) -> dict[str, Any]:
    url = API_URL + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return resp.read().decode("utf-8", errors="replace")


def download_file(url: str, dest: Path, retries: int = 3) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp.replace(dest)
            return
        except (urllib.error.URLError, TimeoutError, OSError):
            if tmp.exists():
                tmp.unlink()
            if attempt == retries:
                raise
            time.sleep(1.5 * attempt)


def license_allowed(lic: str) -> bool:
    return any(lic.startswith(prefix) for prefix in ALLOWED_LICENSE_PREFIXES)


def discover_timedtext_candidates(max_scan: int = 250) -> list[tuple[str, str, str]]:
    """Find (File:title, TimedText:title, lang) pairs from Wikimedia Commons TimedText namespace."""
    results: list[tuple[str, str, str]] = []
    seen_files: set[str] = set()
    for start in ("A", "C", "F", "M", "S", "T", "W"):
        if len(results) >= max_scan:
            break
        data = get_json({
            "action": "query",
            "format": "json",
            "list": "allpages",
            "apnamespace": "102",
            "aplimit": "50",
            "apfrom": start,
        })
        for page in data.get("query", {}).get("allpages", []):
            title = page["title"]
            if not (title.endswith(".srt") or title.endswith(".vtt")):
                continue
            body = title.split("TimedText:", 1)[1]
            parts = body.rsplit(".", 2)
            if len(parts) != 3:
                continue
            filename, lang, _ext = parts
            if not filename.lower().endswith((".webm", ".ogv", ".mp4")):
                continue
            file_title = "File:" + filename
            if file_title not in seen_files:
                seen_files.add(file_title)
                results.append((file_title, title, lang))
        time.sleep(0.15)
    return results


def fetch_file_info(titles: list[str]) -> list[dict[str, Any]]:
    pages_out: list[dict[str, Any]] = []
    for i in range(0, len(titles), 25):
        batch = titles[i : i + 25]
        data = get_json({
            "action": "query",
            "format": "json",
            "titles": "|".join(batch),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata|timestamp",
        })
        pages_out.extend(data.get("query", {}).get("pages", {}).values())
        time.sleep(0.15)
    return pages_out


def fetch_wikitext(title: str) -> str | None:
    data = get_json({
        "action": "query",
        "format": "json",
        "titles": title,
        "prop": "revisions",
        "rvprop": "content",
        "rvslots": "main",
    })
    for page in data.get("query", {}).get("pages", {}).values():
        revs = page.get("revisions") or []
        if revs:
            return revs[0].get("slots", {}).get("main", {}).get("*")
    return None


def page_to_candidate(
    page: dict[str, Any],
    *,
    bucket: str,
    timedtext_title: str | None = None,
    timedtext_lang: str | None = None,
    min_duration: float = 3.5,
    max_duration: float = 75.0,
    max_bytes: int = 12_000_000,
) -> dict[str, Any] | None:
    title = page.get("title", "")
    ii_list = page.get("imageinfo") or []
    if not ii_list:
        return None
    ii = ii_list[0]
    dur = float(ii.get("duration") or 0.0)
    size = int(ii.get("size") or 0)
    mime = str(ii.get("mime") or "")
    url = str(ii.get("url") or "")
    if not url or not mime.startswith("video/"):
        return None
    if not (min_duration <= dur <= max_duration and 40_000 <= size <= max_bytes):
        return None
    meta = ii.get("extmetadata") or {}
    lic = str((meta.get("LicenseShortName") or {}).get("value") or "").strip()
    if not license_allowed(lic):
        return None
    desc = str((meta.get("ImageDescription") or {}).get("value") or "")
    artist = str((meta.get("Artist") or {}).get("value") or "")
    lic_url = str((meta.get("LicenseUrl") or {}).get("value") or "")
    return {
        "title": title,
        "bucket": bucket,
        "url": url,
        "mime": mime,
        "size_bytes": size,
        "duration_s": round(dur, 3),
        "timestamp": ii.get("timestamp"),
        "license": lic,
        "license_url": lic_url,
        "artist": artist[:300],
        "raw_caption": desc,
        "timedtext_title": timedtext_title,
        "timedtext_lang": timedtext_lang,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--target", type=int, default=140, help="Target number of downloaded videos")
    parser.add_argument("--max-bytes", type=int, default=12_000_000)
    parser.add_argument("--max-duration", type=float, default=75.0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    videos_dir = args.output_dir / "videos"
    subs_dir = args.output_dir / "subtitles"
    videos_dir.mkdir(exist_ok=True)
    subs_dir.mkdir(exist_ok=True)

    candidates: list[dict[str, Any]] = []
    seen_titles: set[str] = set()

    # 1. Harvest TimedText-subtitled short videos first.
    print("Scanning Wikimedia TimedText namespace for short subtitled videos...", flush=True)
    tt_pairs = discover_timedtext_candidates(max_scan=200)
    tt_map = {ft: (tt, lang) for ft, tt, lang in tt_pairs}
    for page in fetch_file_info([ft for ft, _, _ in tt_pairs]):
        title = page.get("title", "")
        if title in seen_titles:
            continue
        tt_title, tt_lang = tt_map.get(title, (None, None))
        cand = page_to_candidate(
            page,
            bucket="timedtext",
            timedtext_title=tt_title,
            timedtext_lang=tt_lang,
            max_duration=args.max_duration,
            max_bytes=args.max_bytes,
        )
        if cand:
            seen_titles.add(title)
            candidates.append(cand)
    print(f"TimedText eligible short videos: {len(candidates)}", flush=True)

    # 2. Harvest diverse keyword buckets.
    per_bucket_cap = max(12, (args.target // len(SEARCH_BUCKETS)) + 6)
    for bucket, query in SEARCH_BUCKETS:
        bucket_added = 0
        for offset in (0, 40):
            if bucket_added >= per_bucket_cap:
                break
            try:
                data = get_json({
                    "action": "query",
                    "format": "json",
                    "generator": "search",
                    "gsrnamespace": "6",
                    "gsrsearch": query,
                    "gsrlimit": "40",
                    "gsroffset": str(offset),
                    "prop": "imageinfo",
                    "iiprop": "url|size|mime|extmetadata|timestamp",
                })
            except Exception as err:
                print(f"Search warning ({bucket}): {err}", flush=True)
                break
            for page in data.get("query", {}).get("pages", {}).values():
                title = page.get("title", "")
                if title in seen_titles:
                    continue
                cand = page_to_candidate(
                    page,
                    bucket=bucket,
                    max_duration=args.max_duration,
                    max_bytes=args.max_bytes,
                )
                if cand:
                    seen_titles.add(title)
                    candidates.append(cand)
                    bucket_added += 1
                    if bucket_added >= per_bucket_cap:
                        break
            time.sleep(0.15)
        print(f"Bucket {bucket:18s}: +{bucket_added:2d} (total candidates={len(candidates)})", flush=True)

    # 3. Also grab a few genuinely silent / minimal-caption videos from Category:Videos_without_audio if needed.
    try:
        data = get_json({
            "action": "query",
            "format": "json",
            "generator": "categorymembers",
            "gcmtitle": "Category:Videos_without_audio",
            "gcmtype": "file",
            "gcmlimit": "40",
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata|timestamp",
        })
        silent_added = 0
        for page in data.get("query", {}).get("pages", {}).values():
            title = page.get("title", "")
            if title in seen_titles:
                continue
            cand = page_to_candidate(
                page,
                bucket="no_audio",
                max_duration=args.max_duration,
                max_bytes=args.max_bytes,
            )
            if cand:
                seen_titles.add(title)
                candidates.append(cand)
                silent_added += 1
                if silent_added >= 12:
                    break
        print(f"Bucket no_audio          : +{silent_added:2d} (total candidates={len(candidates)})", flush=True)
    except Exception as err:
        print(f"Category warning (no_audio): {err}", flush=True)

    # 4. Sort deterministically by (bucket != timedtext, size_bytes) and download up to target.
    # Interleave buckets so we get broad diversity even if capped at target.
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    for c in candidates:
        by_bucket.setdefault(c["bucket"], []).append(c)
    for b in by_bucket:
        by_bucket[b].sort(key=lambda x: (x["size_bytes"], x["title"]))

    selected: list[dict[str, Any]] = []
    bucket_names = sorted(by_bucket.keys(), key=lambda b: (0 if b == "timedtext" else 1, b))
    while len(selected) < args.target:
        progressed = False
        for b in bucket_names:
            if by_bucket[b] and len(selected) < args.target:
                selected.append(by_bucket[b].pop(0))
                progressed = True
        if not progressed:
            break

    print(f"Downloading {len(selected)} short Wikimedia Commons videos...", flush=True)
    sources: list[dict[str, Any]] = []
    for idx, cand in enumerate(selected, 1):
        ext = Path(urllib.parse.urlparse(cand["url"]).path).suffix or ".webm"
        slug = hashlib.sha256(cand["title"].encode("utf-8")).hexdigest()[:12]
        exp_id = f"wm-{idx:03d}-{slug}"
        local_video = videos_dir / f"{exp_id}{ext}"
        try:
            download_file(cand["url"], local_video)
        except Exception as err:
            print(f"  Skip {cand['title'][:50]}: download error {err}", flush=True)
            continue

        subtitle_rel = None
        if cand.get("timedtext_title"):
            try:
                srt_text = fetch_wikitext(cand["timedtext_title"])
                if srt_text and srt_text.strip():
                    sub_path = subs_dir / f"{exp_id}.srt"
                    sub_path.write_text(srt_text, encoding="utf-8")
                    subtitle_rel = str(sub_path.relative_to(args.output_dir))
            except Exception:
                pass

        # Strip raw caption on half of no_audio clips ONLY IF Wikimedia caption is empty/trivial naturally;
        # never fabricate or erase real creator captions!
        sources.append({
            "experience_id": exp_id,
            "local_path": str(local_video.relative_to(args.output_dir)),
            "subtitle_path": subtitle_rel,
            "raw_caption": cand["raw_caption"],
            "provenance": {
                "source": "Wikimedia Commons",
                "title": cand["title"],
                "url": cand["url"],
                "page_url": "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(cand["title"].replace(" ", "_")),
                "bucket": cand["bucket"],
                "license": cand["license"],
                "license_url": cand["license_url"],
                "artist": cand["artist"],
                "uploaded_timestamp": cand["timestamp"],
                "timedtext_title": cand.get("timedtext_title"),
                "language": cand.get("timedtext_lang"),
            },
        })
        if idx % 20 == 0 or idx == len(selected):
            total_mb = sum((args.output_dir / s["local_path"]).stat().st_size for s in sources) / 1e6
            print(f"  Downloaded {len(sources)}/{len(selected)} ({total_mb:.1f} MB)", flush=True)
        time.sleep(0.1)

    manifest_path = args.output_dir / "sources.json"
    manifest_path.write_text(json.dumps(sources, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {len(sources)} video source descriptors to {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
