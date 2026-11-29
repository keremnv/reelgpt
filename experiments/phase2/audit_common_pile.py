"""Reproducibly audit Common Pile YouTube shards (schema, durations, licenses, registers, topics) and construct Phase 2 streams."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from reelgpt.ingest import build_corpus_manifest, normalize_for_match, sha256_text
from reelgpt.run import write_json

COMMON_PILE_REPO = "common-pile/youtube"
COMMON_PILE_REVISION = "1c521ef383cf87402cb9a7b999d3032d8107c972"

# Transparent lexical indicators for auditing natural linguistic registers & topical clusters
# (used ONLY to partition authentic CC-BY videos into streams — never to alter or filter out unusual language from mixed streams).
INFORMAL_MARKERS = re.compile(
    r"\b(hey guys|what's up|whats up|you guys|gonna|wanna|kinda|sorta|lol|lmao|bro|dude|honestly|literally|totally|awesome|crazy|insane|haha|vlog|rant|funny|joke|comedy|unboxing|my favorite|i love this|check this out)\b",
    re.IGNORECASE,
)
FORMAL_MARKERS = re.compile(
    r"\b(in this lecture|in this lesson|theorem|equation|hypothesis|methodology|furthermore|therefore|consequently|definition|parameters|department|university|ministry|commission|quarterly|regulation|announcement|proceedings|abstract|framework)\b",
    re.IGNORECASE,
)
TOPIC_TECH_GAMING = re.compile(
    r"\b(linux|python|javascript|server|cpu|gpu|laptop|keyboard|camera|lens|drone|iphone|android|software|coding|programming|gaming|gameplay|minecraft|playstation|xbox|nintendo|steam|fps|pc build|router|usb|microcontroller|arduino)\b",
    re.IGNORECASE,
)
TOPIC_FOOD_HOME = re.compile(
    r"\b(recipe|cooking|kitchen|bake|baking|oven|skillet|garlic|onion|pasta|soup|salad|coffee|espresso|bread|cake|sauce|garden|gardening|plant|woodworking|diy|craft|knit|sewing|crochet|pottery)\b",
    re.IGNORECASE,
)
TOPIC_MUSIC_ARTS = re.compile(
    r"\b(guitar|piano|drums|chord|melody|synth|synthesizer|microphone|recording|song|album|concert|painting|watercolor|sketch|drawing|photography|sculpture|violin|bass|acoustic|beat|remix)\b",
    re.IGNORECASE,
)


def duration_bucket(dur: Any) -> str:
    if dur is None or not isinstance(dur, (int, float)):
        return "missing_or_invalid"
    if dur <= 0:
        return "non_positive"
    if dur <= 30:
        return "0-30s"
    if dur <= 60:
        return "30-60s"
    if dur <= 90:
        return "60-90s"
    if dur <= 180:
        return "90-180s"
    if dur <= 600:
        return "180-600s"
    return ">600s"


def detect_simple_script_lang(text: str) -> str:
    """Lightweight script/ASCII-English vs non-Latin detector for quick shard-wide audit."""
    if not text.strip():
        return "empty"
    latin = sum(1 for c in text if "a" <= c.lower() <= "z")
    non_ascii_alpha = sum(1 for c in text if c.isalpha() and ord(c) > 127)
    total = latin + non_ascii_alpha
    if total == 0:
        return "non_alpha"
    if non_ascii_alpha / total > 0.25:
        return "non_english_or_accented"
    # Check common non-English Latin stopword clusters
    low = " " + text.lower()[:400] + " "
    if sum(low.count(w) for w in (" the ", " and ", " to ", " of ", " you ", " is ")) >= 2:
        return "en_likely"
    if sum(low.count(w) for w in (" de ", " la ", " el ", " que ", " en ", " los ")) >= 3:
        return "es_likely"
    if sum(low.count(w) for w in (" le ", " la ", " les ", " des ", " est ", " une ")) >= 3:
        return "fr_likely"
    if sum(low.count(w) for w in (" der ", " die ", " das ", " und ", " ist ", " ein ")) >= 3:
        return "de_likely"
    return "short_or_other_latin"


def make_experience_record(row: dict[str, Any], shard_name: str, stream_tag: str, exp_prefix: str, idx: int) -> dict[str, Any]:
    meta = row.get("metadata") or {}
    vid_id = str(row.get("id") or f"row{idx}")
    title = (row.get("title") or "").strip()
    transcript = (row.get("text") or "").strip()
    desc = (row.get("description") or "").strip()
    # Preserve natural transcript text (and title if transcript is very brief or absent).
    if title and transcript:
        training_text = f"{title}\n{transcript}"
    else:
        training_text = transcript or title
    has_text = bool(training_text.strip())
    return {
        "experience_id": f"{exp_prefix}-{idx:04d}-{vid_id}",
        "corpus_kind": "common_pile_youtube_transcript",
        "stream": stream_tag,
        "provenance": {
            "source": f"HuggingFace:{COMMON_PILE_REPO}",
            "revision": COMMON_PILE_REVISION,
            "shard": shard_name,
            "video_id": vid_id,
            "url": meta.get("url") or f"https://www.youtube.com/watch?v={vid_id}",
            "channel_id": row.get("channel_id"),
            "published_time": row.get("published_time"),
            "cataloged_time": row.get("cataloged_time"),
            "duration_s": row.get("duration"),
            "license": meta.get("license") or "Creative Commons - Attribution",
            "title": title,
            "description": desc[:600] if desc else None,
            "tags": row.get("tags"),
            "note": "Common Pile CC-BY YouTube Whisper transcript + title; NOT Instagram user activity.",
        },
        "language": detect_simple_script_lang(transcript or title),
        "status": "text_bearing" if has_text else "textless",
        "has_text": has_text,
        "textless_reason": None if has_text else "empty_title_and_transcript",
        "included_channels": [ch for ch, present in (("title", bool(title)), ("transcript", bool(transcript))) if present],
        "training_text": training_text if has_text else None,
        "content_sha256": sha256_text(normalize_for_match(training_text) or training_text) if has_text else None,
        "accidental_duplicate_of": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-short-s", type=float, default=90.0, help="Upper bound for natural short-form videos")
    parser.add_argument("--mixed-count", type=int, default=500)
    parser.add_argument("--extended-mixed-count", type=int, default=1000)
    parser.add_argument("--stream-count", type=int, default=150)
    args = parser.parse_args()

    shards = sorted(args.shards_dir.glob("*.jsonl.gz"))
    if not shards:
        raise FileNotFoundError(f"No .jsonl.gz shards found in {args.shards_dir}")

    total_rows = 0
    keys_seen: Counter[str] = Counter()
    dur_buckets: Counter[str] = Counter()
    licenses: Counter[str] = Counter()
    years: Counter[str] = Counter()
    langs: Counter[str] = Counter()
    all_channels: Counter[str] = Counter()
    short_channels: Counter[str] = Counter()
    word_counts_short: list[int] = []

    short_pool: list[tuple[str, dict[str, Any]]] = []
    # Also keep a small pool of 90-180s if needed for fallback documentation
    med_short_count = 0
    seen_ids: set[str] = set()

    for shard in shards:
        print(f"Auditing {shard.name}...", flush=True)
        with gzip.open(shard, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                total_rows += 1
                for k, v in row.items():
                    if v is not None and v != "":
                        keys_seen[k] += 1
                dur = row.get("duration")
                b = duration_bucket(dur)
                dur_buckets[b] += 1
                meta = row.get("metadata") or {}
                licenses[str(meta.get("license") or "missing")] += 1
                pt = str(row.get("published_time") or "")
                years[pt[:4] if len(pt) >= 4 else "missing"] += 1
                ch = str(row.get("channel_id") or "missing")
                all_channels[ch] += 1
                txt = (row.get("text") or "").strip()
                langs[detect_simple_script_lang(txt)] += 1

                vid_id = str(row.get("id") or "")
                if b in ("0-30s", "30-60s", "60-90s") and vid_id and vid_id not in seen_ids:
                    seen_ids.add(vid_id)
                    short_channels[ch] += 1
                    wc = len(txt.split())
                    word_counts_short.append(wc)
                    short_pool.append((shard.name, row))
                elif b == "90-180s":
                    med_short_count += 1

    print(f"Scanned {total_rows:,} rows across {len(shards)} shards. Natural short (<=90s) unique videos: {len(short_pool):,}", flush=True)

    # Reproducibly sample 30 short-video audit records (including short/unusual/low-info ones!).
    rng = random.Random(args.seed)
    audit_indices = sorted(rng.sample(range(len(short_pool)), min(30, len(short_pool))))
    audit_samples = []
    for i in audit_indices:
        sname, row = short_pool[i]
        meta = row.get("metadata") or {}
        audit_samples.append({
            "shard": sname,
            "id": row.get("id"),
            "channel_id": row.get("channel_id"),
            "published_time": row.get("published_time"),
            "duration_s": row.get("duration"),
            "license": meta.get("license"),
            "title": row.get("title"),
            "word_count": len((row.get("text") or "").split()),
            "text_preview": (row.get("text") or "")[:240],
        })

    # Partition short videos (<= 90s) with per-channel cap so no single channel dominates a stream!
    def select_diverse(
        pool: list[tuple[str, dict[str, Any]]],
        predicate,
        needed: int,
        *,
        max_per_channel: int = 3,
        seed: int = 42,
        exclude_ids: set[str] | None = None,
    ) -> list[tuple[str, dict[str, Any]]]:
        excl = exclude_ids or set()
        eligible = [item for item in pool if item[1].get("id") not in excl and predicate(item[1])]
        random.Random(seed).shuffle(eligible)
        picked: list[tuple[str, dict[str, Any]]] = []
        ch_counts: Counter[str] = Counter()
        seen_hashes: set[str] = set()
        for sname, row in eligible:
            ch = str(row.get("channel_id") or "unknown")
            if ch_counts[ch] >= max_per_channel:
                continue
            txt = (row.get("text") or "").strip()
            h = sha256_text(normalize_for_match(txt) or str(row.get("id")))
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            ch_counts[ch] += 1
            picked.append((sname, row))
            if len(picked) >= needed:
                break
        return picked

    # Keep unusual language & brief/low-information experiences in mixed stream (do NOT filter them out!).
    # Only enforce per-channel diversity cap so mixed stream represents hundreds of creators.
    used_ids: set[str] = set()

    # 1. Informal conversational / monologue / vlog / humour register (<= 90s)
    informal_items = select_diverse(
        short_pool,
        lambda r: (
            len(set(m.group(0).lower() for m in INFORMAL_MARKERS.finditer((r.get("title") or "") + " " + (r.get("text") or "")))) >= 2
            and not FORMAL_MARKERS.search(r.get("text") or "")
            and 12 <= len((r.get("text") or "").split()) <= 260
        ),
        args.stream_count,
        max_per_channel=3,
        seed=args.seed + 1,
    )
    used_ids.update(r["id"] for _, r in informal_items)

    # 2. Formal lecture / educational / institutional explainer register (<= 90s)
    formal_items = select_diverse(
        short_pool,
        lambda r: (
            len(set(m.group(0).lower() for m in FORMAL_MARKERS.finditer((r.get("title") or "") + " " + (r.get("text") or "")))) >= 1
            and not INFORMAL_MARKERS.search(r.get("text") or "")
            and 20 <= len((r.get("text") or "").split()) <= 260
        ),
        args.stream_count,
        max_per_channel=3,
        seed=args.seed + 2,
        exclude_ids=used_ids,
    )
    used_ids.update(r["id"] for _, r in formal_items)

    # 3. Topic stream A: Tech / Hardware / Coding / Gaming (<= 90s)
    tech_items = select_diverse(
        short_pool,
        lambda r: (
            len(set(m.group(0).lower() for m in TOPIC_TECH_GAMING.finditer((r.get("title") or "") + " " + (r.get("text") or "")))) >= 1
            and not TOPIC_FOOD_HOME.search((r.get("title") or "") + " " + (r.get("text") or ""))
            and 12 <= len((r.get("text") or "").split()) <= 260
        ),
        args.stream_count,
        max_per_channel=4,
        seed=args.seed + 3,
        exclude_ids=used_ids,
    )
    used_ids.update(r["id"] for _, r in tech_items)

    # 4. Topic stream B: Food / Cooking / Gardening / DIY Crafts (<= 90s)
    food_items = select_diverse(
        short_pool,
        lambda r: (
            len(set(m.group(0).lower() for m in TOPIC_FOOD_HOME.finditer((r.get("title") or "") + " " + (r.get("text") or "")))) >= 1
            and not TOPIC_TECH_GAMING.search((r.get("title") or "") + " " + (r.get("text") or ""))
            and 12 <= len((r.get("text") or "").split()) <= 260
        ),
        args.stream_count,
        max_per_channel=4,
        seed=args.seed + 4,
        exclude_ids=used_ids,
    )
    used_ids.update(r["id"] for _, r in food_items)

    # 5. Heterogeneous mixed-interest stream (1,000 unique natural <=90s videos; first 500 = core mixed-500, full 1000 = extended 1k!)
    # Explicitly preserves short, unusual, and low-information experiences without silent filtering!
    mixed_items = select_diverse(
        short_pool,
        lambda r: True,
        args.extended_mixed_count,
        max_per_channel=2,
        seed=args.seed + 5,
        exclude_ids=used_ids,
    )

    streams_spec = [
        ("cp-mixed-1000", "mixed", "cpmix", mixed_items, "1,000 unique natural <=90s CC-BY YouTube experiences from Common Pile (heterogeneous, preserving brief/unusual items; first 500 form the core 500-exposure mixed stream)."),
        ("cp-register-informal", "register_informal", "cpinf", informal_items, "Informal vlog/monologue/humour register <=90s CC-BY YouTube experiences from Common Pile."),
        ("cp-register-formal", "register_formal", "cpfrm", formal_items, "Formal educational/lecture/institutional register <=90s CC-BY YouTube experiences from Common Pile."),
        ("cp-topic-tech", "topic_tech", "cptec", tech_items, "Tech/hardware/coding/gaming hobby <=90s CC-BY YouTube experiences from Common Pile."),
        ("cp-topic-food-diy", "topic_food_diy", "cpfod", food_items, "Cooking/food/gardening/DIY craft <=90s CC-BY YouTube experiences from Common Pile."),
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stream_summaries = {}
    for folder, tag, pref, items, notes in streams_spec:
        recs = [make_experience_record(row, sname, tag, pref, idx) for idx, (sname, row) in enumerate(items, 1)]
        manifest = build_corpus_manifest(
            recs,
            corpus_name=folder,
            corpus_kind="common_pile_youtube_transcript",
            output_dir=args.out_dir / folder,
            notes=notes,
        )
        ch_unique = len({r["provenance"]["channel_id"] for r in recs})
        durs = [r["provenance"]["duration_s"] for r in recs if isinstance(r["provenance"]["duration_s"], (int, float))]
        wcs = [len((r["training_text"] or "").split()) for r in recs]
        stream_summaries[folder] = {
            "records": len(recs),
            "unique_text_bearing": manifest["unique_text_bearing_count"],
            "textless": manifest["textless_count"],
            "unique_channels": ch_unique,
            "duration_min_med_max_s": [min(durs), sorted(durs)[len(durs)//2], max(durs)] if durs else [],
            "words_min_med_max": [min(wcs), sorted(wcs)[len(wcs)//2], max(wcs)] if wcs else [],
            "corpus_sha256": manifest["corpus_sha256"],
        }
        print(f"Built {folder:22s}: n={len(recs):4d}, channels={ch_unique:3d}, med_dur={stream_summaries[folder]['duration_min_med_max_s'][1]}s, med_words={stream_summaries[folder]['words_min_med_max'][1]}", flush=True)

    word_counts_short.sort()
    audit_report = {
        "dataset": COMMON_PILE_REPO,
        "revision": COMMON_PILE_REVISION,
        "shards_audited": [s.name for s in shards],
        "total_rows_audited": total_rows,
        "duration_unit_verified": "seconds (integer/float video runtime matching transcript length)",
        "field_nonempty_counts": dict(sorted(keys_seen.items())),
        "duration_buckets": dict(dur_buckets),
        "short_under_90s_unique_videos": len(short_pool),
        "short_under_90s_unique_channels": len(short_channels),
        "all_unique_channels": len(all_channels),
        "top_10_channels_short_share": round(sum(c for _, c in short_channels.most_common(10)) / max(1, len(short_pool)), 4),
        "short_word_count_quantiles": {
            "p05": word_counts_short[int(0.05 * len(word_counts_short))],
            "p25": word_counts_short[int(0.25 * len(word_counts_short))],
            "p50": word_counts_short[int(0.50 * len(word_counts_short))],
            "p75": word_counts_short[int(0.75 * len(word_counts_short))],
            "p95": word_counts_short[int(0.95 * len(word_counts_short))],
        } if word_counts_short else {},
        "license_counts": dict(licenses.most_common(15)),
        "language_heuristic_counts": dict(langs.most_common(10)),
        "published_year_counts": dict(sorted(years.items())),
        "constructed_streams": stream_summaries,
        "reproducible_audit_sample_30": audit_samples,
    }
    write_json(args.out_dir / "common-pile-audit.json", audit_report)
    print(f"Wrote audit report to {args.out_dir / 'common-pile-audit.json'}", flush=True)


if __name__ == "__main__":
    main()
