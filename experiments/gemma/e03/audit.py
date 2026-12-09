"""Compare real archived observations with historical and current selection."""

import argparse
from collections import Counter
import json
from pathlib import Path

from reelgpt.ingest import _is_runaway_whisper_loop, format_training_representations, select_training_observations
from reelgpt.run import digest, write_json

CORPUS = Path("corpora/phase2/peertube-ingested")
# Purposeful coverage of partial overlaps, mixed tracks, visual text, persistent OCR and caption-only records.
SAMPLE = {1, 3, 5, 6, 12, 14, 16, 18, 21, 27, 29, 32, 43, 47, 49, 55, 57, 59, 64, 65}


def audit(corpus_dir, output):
    source = corpus_dir / "corpus.jsonl"
    manifest = json.loads((corpus_dir / "manifest.json").read_text())
    if digest(source) != manifest["corpus_sha256"]:
        raise ValueError("Archived observation corpus checksum differs")
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    audit_rows = []
    for row in rows:
        e = row["extraction"]
        speech, ocr = e["speech_merge"]["segments"], e["ocr"]["items"]
        args = (e["caption"] or "", speech, ocr)
        legacy = format_training_representations(*args, legacy_containment=True)
        if legacy["representations"] != row["representations"]:
            raise ValueError(f"Legacy replay differs for {row['experience_id']}")
        _, old_speech, old_ocr = select_training_observations(*args, legacy_containment=True)
        _, new_speech, new_ocr = select_training_observations(*args)
        current = format_training_representations(*args)
        audit_rows.append({
            "id": row["experience_id"], "sample": int(row["experience_id"].split("-")[1]) in SAMPLE,
            "historical_channels": row["included_channels"], "current_channels": current["included_channels"],
            "asr_accepted": len(e["asr"]["segments"]), "subtitle_cues": len(e["subtitles"]),
            "suppressed_asr_as_subtitle_echo": e["speech_merge"]["suppressed_asr_count"],
            "fused_speech_segments": len(speech),
            "accepted_asr_now_flagged_as_runaway": sum(_is_runaway_whisper_loop(s["text"]) for s in e["asr"]["segments"]),
            "raw_ocr_count": e["ocr"]["raw_count"], "merged_ocr_count": len(ocr),
            "ocr_speech_echoes": e["ocr"]["suppressed_speech_echo_count"],
            "persistent_overlay_count": e["ocr"]["persistent_overlay_count"],
            "historical_speech_kept": len(old_speech), "current_speech_kept": len(new_speech),
            "historical_ocr_kept": len(old_ocr), "current_ocr_kept": len(new_ocr),
            "speech_missing_start": sum(s.get("start_s") is None for s in speech),
            "ocr_missing_start": sum(o.get("first_seen_s") is None for o in ocr),
            "changed_by_directional_containment": current["training_text"] != row["training_text"],
        })
    sums = ("asr_accepted", "subtitle_cues", "suppressed_asr_as_subtitle_echo", "accepted_asr_now_flagged_as_runaway",
            "raw_ocr_count", "merged_ocr_count", "ocr_speech_echoes", "persistent_overlay_count",
            "historical_speech_kept", "current_speech_kept", "historical_ocr_kept", "current_ocr_kept",
            "speech_missing_start", "ocr_missing_start", "changed_by_directional_containment")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {
        "source_sha256": digest(source), "records": len(rows), "sample_size": len(SAMPLE),
        "historical_channel_combinations": dict(Counter("+".join(row["included_channels"]) for row in rows)),
        "sample_reviewed": [r["id"] for r in audit_rows if r["sample"]],
        "totals": {key: sum(r[key] for r in audit_rows) for key in sums},
        "observations": audit_rows,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    args = parser.parse_args()
    audit(args.corpus, args.output)
