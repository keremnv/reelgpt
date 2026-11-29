"""Acquire a separately labelled Apache-2.0 text-only natural-language corpus for 500-exposure longitudinal studies."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from reelgpt.ingest import build_corpus_manifest, normalize_for_match, sha256_text

USER_AGENT = "ReelGPT-Research/0.2 (non-commercial ML research; https://github.com/keremnv/reelgpt)"
ROWS_API = "https://datasets-server.huggingface.co/rows"
SEARCH_API = "https://datasets-server.huggingface.co/search"
DATASET = "fancyzhx/amazon_polarity"
CONFIG = "amazon_polarity"
SPLIT = "test"
LICENSE = "apache-2.0"

COFFEE_TERMS = re.compile(
    r"\b(espresso|coffee|barista|roast|roasted|beans|cappuccino|latte|french press|grinder|crema|caffeine|brew|brewing|arabica|keurig|mocha)\b",
    re.IGNORECASE,
)
GUITAR_TERMS = re.compile(
    r"\b(guitar|fretboard|strings|amplifier|amp|pedal|fender|gibson|acoustic|distortion|overdrive|chord|chords|strumming|pickups|tuner|stratocaster|telecaster)\b",
    re.IGNORECASE,
)


def fetch_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, 5):
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt == 4:
                raise
            time.sleep(1.5 * attempt)
    raise RuntimeError("unreachable")


def format_post(row: dict[str, Any]) -> str:
    title = str(row.get("title") or "").strip()
    content = str(row.get("content") or "").strip()
    if title and content:
        return f"{title}\n{content}"
    return content or title


def is_good_short_text(text: str, min_words: int = 18, max_words: int = 120) -> bool:
    words = text.split()
    return min_words <= len(words) <= max_words


def make_record(exp_id: str, row_idx: int, row: dict[str, Any], topic: str) -> dict[str, Any]:
    text = format_post(row)
    return {
        "experience_id": exp_id,
        "corpus_kind": "rights_cleared_text_only",
        "topic": topic,
        "provenance": {
            "source": f"HuggingFace:{DATASET}",
            "config": CONFIG,
            "split": SPLIT,
            "row_idx": row_idx,
            "license": LICENSE,
            "label": row.get("label"),
            "note": "Separately labelled text-only human review corpus; NOT video or Instagram Reel ingestion.",
        },
        "language": "en",
        "status": "text_bearing",
        "has_text": True,
        "textless_reason": None,
        "included_channels": ["text_only_post"],
        "training_text": text,
        "content_sha256": sha256_text(normalize_for_match(text)),
        "accidental_duplicate_of": None,
    }


def fetch_topic_rows(query: str, pattern: re.Pattern[str], needed: int, prefix: str, topic: str, seen_hashes: set[str]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    offset = 0
    while len(records) < needed and offset < 2000:
        url = SEARCH_API + "?" + urllib.parse.urlencode({
            "dataset": DATASET,
            "config": CONFIG,
            "split": SPLIT,
            "query": query,
            "offset": str(offset),
            "length": "100",
        })
        data = fetch_json(url)
        rows = data.get("rows") or []
        if not rows:
            break
        for entry in rows:
            row = entry["row"]
            row_idx = int(entry["row_idx"])
            text = format_post(row)
            if not is_good_short_text(text):
                continue
            # Require at least 2 domain term hits so sustained-topic streams are sharply thematic.
            if len(set(m.group(0).casefold() for m in pattern.finditer(text))) < 2:
                continue
            chash = sha256_text(normalize_for_match(text))
            if chash in seen_hashes:
                continue
            seen_hashes.add(chash)
            slug = hashlib.sha256(f"{DATASET}:{SPLIT}:{row_idx}".encode()).hexdigest()[:10]
            records.append(make_record(f"{prefix}-{len(records)+1:03d}-{slug}", row_idx, row, topic))
            if len(records) >= needed:
                break
        offset += 100
        time.sleep(0.15)
    return records


def fetch_diverse_rows(needed: int, seen_hashes: set[str]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    # Sample evenly across the 400k test split at deterministic strides for broad topic diversity.
    stride = 750
    for batch_idx in range(0, 60):
        if len(records) >= needed:
            break
        offset = batch_idx * stride
        url = ROWS_API + "?" + urllib.parse.urlencode({
            "dataset": DATASET,
            "config": CONFIG,
            "split": SPLIT,
            "offset": str(offset),
            "length": "100",
        })
        data = fetch_json(url)
        for entry in data.get("rows") or []:
            row = entry["row"]
            row_idx = int(entry["row_idx"])
            text = format_post(row)
            if not is_good_short_text(text):
                continue
            # Exclude coffee/guitar items from diverse baseline so Topic A/B probes stay clean!
            if COFFEE_TERMS.search(text) or GUITAR_TERMS.search(text):
                continue
            chash = sha256_text(normalize_for_match(text))
            if chash in seen_hashes:
                continue
            seen_hashes.add(chash)
            slug = hashlib.sha256(f"{DATASET}:{SPLIT}:{row_idx}".encode()).hexdigest()[:10]
            records.append(make_record(f"txt-div-{len(records)+1:03d}-{slug}", row_idx, row, "diverse"))
            if len(records) >= needed:
                break
        time.sleep(0.12)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--diverse-count", type=int, default=500)
    parser.add_argument("--topic-count", type=int, default=120)
    args = parser.parse_args()

    seen: set[str] = set()
    print("Fetching Topic A (coffee/espresso)...", flush=True)
    coffee = fetch_topic_rows("espresso coffee roast beans", COFFEE_TERMS, args.topic_count, "txt-cof", "coffee", seen)
    print(f"  Topic A coffee: {len(coffee)}", flush=True)

    print("Fetching Topic B (guitar/music gear)...", flush=True)
    guitar = fetch_topic_rows("guitar amp pedal strings fretboard", GUITAR_TERMS, args.topic_count, "txt-gtr", "guitar", seen)
    print(f"  Topic B guitar: {len(guitar)}", flush=True)

    print("Fetching diverse natural-language baseline (excluding coffee/guitar)...", flush=True)
    diverse = fetch_diverse_rows(args.diverse_count, seen)
    print(f"  Diverse natural text: {len(diverse)}", flush=True)

    for name, recs, notes in [
        ("text-diverse-500", diverse, "500 unique natural human reviews (Apache 2.0, excluding coffee/guitar); separately labelled text-only corpus."),
        ("text-topic-coffee", coffee, "120 unique coffee/espresso human reviews (Apache 2.0); separately labelled text-only topic stream."),
        ("text-topic-guitar", guitar, "120 unique guitar/music-gear human reviews (Apache 2.0); separately labelled text-only topic stream."),
    ]:
        manifest = build_corpus_manifest(
            recs,
            corpus_name=name,
            corpus_kind="rights_cleared_text_only",
            output_dir=args.output_root / name,
            notes=notes,
        )
        print(f"Wrote {name}: {manifest['unique_text_bearing_count']} unique texts (sha256={manifest['corpus_sha256'][:12]})", flush=True)


if __name__ == "__main__":
    main()
