"""Review the archived Commons corpus against exact file and first-page revisions."""
import argparse
from collections import Counter
import hashlib
from html import unescape
from pathlib import Path
import re
from urllib.parse import urljoin

from experiments.gemma.validate import json_digest, read_json
from experiments.open_video.commons import ARCHIVE
from reelgpt.run import digest, write_json

REVIEW = Path(__file__).with_name("review.json")
SEED = "reelgpt-open-video-2026-12-10-v1"
QUOTAS = {"animation": 2, "culture": 3, "documentary": 3, "nature": 3,
          "practical": 3, "science": 3, "technology": 3}
CHANNELS = ("caption", "asr", "subtitles", "ocr")
COMMONS = "https://commons.wikimedia.org/"


def licence_tier(licence_name, licence_urls=()):
    """Prefer CC0, verified public domain and CC BY ahead of ShareAlike licences."""
    text = f"{licence_name or ''} {' '.join(licence_urls)}".casefold()
    if "by-sa" in text or "sharealike" in text:
        return 1
    return 0


def plain(html):
    return " ".join(unescape(re.sub(r"<[^>]+>", "", html)).split())


def page_caption(content):
    """Extract initial literal description from the reviewed own-work template forms."""
    match = re.search(r"(?im)^\|\s*description\s*=\s*([^\n]+)", content)
    if not match:
        raise ValueError("No initial creator description")
    value = match[1].strip()
    localized = re.match(r"\{\{[a-z-]+\|(?:1=)?([^{}]+)\}\}", value)
    if localized:
        return localized[1].strip()
    if "{{" in value or "[[" in value:
        raise ValueError("Creator description needs a reviewed parser")
    return value


def audit(evidence, oldest, http, archive_root, review):
    from json import loads

    archive_hash = digest(ARCHIVE)
    header = read_json(ARCHIVE.with_name("manifest.json"))
    if archive_hash != header["corpus_sha256"] or archive_hash != evidence["archive_sha256"]:
        raise ValueError("Historical corpus hash differs")
    historical = {r["experience_id"]: r for r in map(loads, ARCHIVE.read_text().splitlines())}
    sources = {r["experience_id"]: r for r in read_json(archive_root / "sources.json")}
    decisions = [(key, "eligible", value[3]) for key, value in review["eligible"].items()]
    for status in ("provisional", "held"):
        decisions.extend((key, status, reason) for keys, reason in review[status] for key in keys.split())
    counts = Counter(key for key, _, _ in decisions)
    if counts != Counter(key.split("-")[1] for key in historical):
        raise ValueError("Audit decisions must cover each historical record exactly once")
    decisions = {k: (s, r) for k, s, r in decisions}
    audited, captions = [], {}
    if set(historical) != {r["id"] for r in evidence["records"]}:
        raise ValueError("Evidence membership differs from the archive")
    for row in evidence["records"]:
        key, page = row["id"], row["page"]
        idx = key.split("-")[1]
        original, source = historical[key], sources[key]
        fi = page["imageinfo"][0]
        current = page["revisions"][0]
        first = oldest[key]
        metadata = {name: item["value"] for name, item in fi["extmetadata"].items()}
        path = archive_root / source["local_path"]
        sha256 = digest(path) if path.is_file() else None
        if sha256 != original["media"]["media_sha256"]:
            raise ValueError(f"Historical retained media hash differs: {key}")
        with path.open("rb") as stream:
            sha1 = hashlib.file_digest(stream, "sha1").hexdigest()
        if sha1 != fi["sha1"] or path.stat().st_size != fi["size"]:
            raise ValueError(f"Current and archived file differ: {key}")
        status, reason = decisions[idx]
        category, channels, language, _ = review["eligible"].get(idx, (None, [], None, None))
        creator = first.get("user") if "caption" in channels else None
        if creator:
            caption = page_caption(first["slots"]["main"]["content"])
            captions[key] = caption
        current_markup = current["slots"]["main"]["content"]
        source_line = re.search(r"(?im)^\|\s*source\s*=\s*([^\n]+)", current_markup)
        review_lines = [line for line in current_markup.splitlines() if "review" in line.lower() and "{{" in line]
        license_url = metadata.get("LicenseUrl")
        if metadata.get("LicenseShortName") == "CC0" and not license_url:
            license_url = "https://creativecommons.org/publicdomain/zero/1.0/"
        if status == "eligible" and (not license_url or not channels):
            raise ValueError(f"Eligible file lacks a versioned licence or channels: {key}")
        artist = plain(metadata.get("Artist", ""))
        audited.append({
            "id": key, "source": "Wikimedia Commons", "source_id": page["pageid"],
            "title": page["title"], "page_url": fi["descriptionurl"], "asset_url": fi["url"].split("?")[0],
            "file_uploaded_at": fi["timestamp"], "file_sha1": sha1, "file_sha256": sha256,
            "file_size_bytes": fi["size"], "original_http_check": http.get(key),
            "artist": artist, "credit": plain(metadata.get("Credit", "")),
            "current_revision_url": urljoin(COMMONS, f"w/index.php?oldid={current['revid']}"),
            "current_revision_sha256": json_digest(current_markup),
            "initial_revision_url": urljoin(COMMONS, f"w/index.php?oldid={first['revid']}"),
            "initial_revision_sha256": json_digest(first["slots"]["main"]["content"]),
            "media_licence": metadata.get("LicenseShortName"),
            "media_licence_marker": metadata.get("License"), "media_licence_url": license_url,
            "original_source_reference": source_line[1] if source_line else None,
            "licence_review_markers": review_lines,
            "catalogue_description_sha256": json_digest(metadata.get("ImageDescription")),
            "description_role": "separate page metadata; current text not selected",
            "initial_caption_author": creator, "initial_caption_sha256": json_digest(captions[key]) if creator else None,
            "caption_licence_url": review["commons_caption_license"] if creator else None,
            "status": status, "reason": reason, "category": category, "channels": {
                channel: "private_training_candidate" if channel in channels else "excluded_or_absent"
                for channel in CHANNELS},
            "language_evidence": language, "archived_language": original["language"],
            "archived_duration_s": original["media"]["duration_s"],
            "archived_has_text": original["has_text"], "archived_channels": original["included_channels"],
            "archived_duplicate_of": original["accidental_duplicate_of"],
        })
    return {"date": review["date"], "archive_sha256": archive_hash, "records": audited}, captions


def select(commons, netflix, supplement=None):
    rows = []
    for cohort_name, bundle in (("historical", commons), ("supplementary", supplement)):
        if not bundle:
            continue
        for row in bundle["records"]:
            if row["status"] != "eligible" or row.get("archived_duplicate_of"):
                continue
            channels = [key for key, status in row["channels"].items() if status == "private_training_candidate"]
            owner = (row.get("artist") or row.get("initial_caption_author") or row["id"]).casefold()
            if owner.startswith("unknown author"):
                owner = f"unknown:{row['id']}"
            rows.append({
                "id": row["id"], "source": row["source"], "cohort": cohort_name,
                "asset_url": row["asset_url"],
                "expected_sha256": row.get("file_sha256"),
                "expected_sha1": row.get("file_sha1"),
                "size_bytes": row["file_size_bytes"],
                "rights_record_sha256": json_digest(row), "category": row["category"],
                "language": row["language_evidence"], "owner": owner, "channels": channels,
                "licence": row.get("media_licence"),
                "licence_tier": licence_tier(row.get("media_licence"), [row.get("media_licence_url") or ""]),
            })
    for row in netflix["records"]:
        if row["status"] == "eligible":
            obj = next(o for o in row["objects"] if o["key"] == row["asset"])
            rows.append({
                "id": row["id"], "source": "Netflix Open Content", "cohort": "netflix",
                "asset_url": row["asset_url"],
                "expected_sha256": None, "expected_sha1": None, "size_bytes": obj["size_bytes"],
                "rights_record_sha256": json_digest(row), "category": row["category"],
                "language": row["language"], "owner": row["artist"].casefold(), "channels": row["channels"],
                "licence": "CC BY 3.0 / CC BY 4.0",
                "licence_tier": licence_tier(None, row.get("licenses", ())),
            })
    for row in rows:
        row["selection_hash"] = json_digest([SEED, row["id"]])
    # Preserve scarce in-media channels (subtitles, ASR, OCR), then prioritise CC0/PD/CC BY over BY-SA,
    # then break all ties by content-blind seeded hash.
    ranked = sorted(rows, key=lambda r: (
        not any(ch in r["channels"] for ch in ("subtitles", "asr", "ocr")),
        "subtitles" not in r["channels"],
        "asr" not in r["channels"],
        r["licence_tier"],
        r["selection_hash"],
    ))
    used = set()
    category_counts = Counter()
    selected = []
    for row in ranked:
        if row["owner"] in used:
            row["selection"] = "same_creator"
        elif category_counts[row["category"]] == QUOTAS[row["category"]]:
            row["selection"] = "category_full"
        else:
            row["selection"] = "selected"
            used.add(row["owner"])
            category_counts[row["category"]] += 1
            selected.append(row)
    # Record a deterministic intake order once, before extraction.
    selected.sort(key=lambda row: row["selection_hash"])
    return {
        "seed": SEED, "quotas": QUOTAS,
        "selection_policy": "In-media channels (subtitles > asr > ocr) before caption-only; CC0/PD/CC BY before CC BY-SA; one work per creator; seeded SHA-256 tie-break and intake order.",
        "candidate_pool": sorted(ranked, key=lambda row: row["id"]),
        "synthetic_intake_order": [row["id"] for row in selected],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(".local/open-video"))
    parser.add_argument("--archive", type=Path, default=Path(".local/overnight-media"))
    parser.add_argument("--output", type=Path, default=Path("results/open-video"))
    args = parser.parse_args()
    root = args.workspace
    evidence = read_json(root / "commons-evidence.json")
    oldest = read_json(root / "commons-first.json")
    http = read_json(root / "commons-http.json")
    reviewed, captions = audit(evidence, oldest, http, args.archive, read_json(REVIEW))
    write_json(args.output / "commons-audit.json", reviewed)
    write_json(root / "creator-captions.json", captions)
    supp_path = args.output / "commons-supplement-audit.json"
    supplement = read_json(supp_path) if supp_path.is_file() else None
    write_json(
        args.output / "selection.json",
        select(reviewed, read_json(args.output / "netflix-audit.json"), supplement),
    )


if __name__ == "__main__":
    main()
