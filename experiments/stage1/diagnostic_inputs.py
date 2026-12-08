"""Build the channel-limited payload from the retained, locked Stage 1 sources."""

import argparse
import json
import re
from pathlib import Path

from reelgpt.media import ffmpeg
from reelgpt.run import digest, write_json

ARCHIVE_SHA = "fd51dc1692d83d29f42ea2d3cd0b4857e16ac4dc8576646f2a81bc9d75521d8f"
ROOT = Path(__file__).resolve().parents[2]
VISUAL = ("wm-073-7fc4ecf8bbf7", "wm-045-4640a67ef086", "wm-031-ba2762bbdaf6", "wm-024-212207e3b2d4")
AUDIO = {"pt-027-69dd5c006c1b": (0, 12, 28), "wm-013-0ee8fe1d8aec": (0, 8, 16), "wm-031-ba2762bbdaf6": (0, 6)}
CAPTIONS = {"pt-027-69dd5c006c1b", "wm-110-82ed9e367e8f", "wm-045-4640a67ef086"}
REVIEW = tuple(dict.fromkeys((*VISUAL, *AUDIO, "wm-025-99c5dc36de4f", "wm-110-82ed9e367e8f")))
CREDITS = dict(zip(REVIEW, (
    "Yourusernamewillbepublic2", "Le Creuset", "Lulumara", "13hartc",
    "ZDF/Terra X/Bilderfest/Julia Nölker/Tobias Bauer/Maximilian Heß",
    "LKorhonen", "DanielT200", "Swantata",
)))


def extract_frames(source, item, directory):
    directory.mkdir()
    manifest = []
    for index in range(8):
        requested = item["media"]["duration_s"] * index / 8
        output = directory / f"frame-{index:02}.png"
        result = ffmpeg("-ss", f"{requested:.6f}", "-copyts", "-i", source, "-map", "0:v:0",
                        "-vf", "scale=448:448:force_original_aspect_ratio=decrease,showinfo",
                        "-frames:v", "1", "-threads:v", "1", output, capture=True)
        match = re.search(rb"\bn:\s*0\s+pts:\s*-?\d+\s+pts_time:([\d.e+-]+)", result.stderr)
        if match is None or not output.is_file():
            raise RuntimeError(f"Missing decoded frame at {requested:.3f}s")
        manifest.append({"file": output.name, "index": index, "seconds": float(match[1]),
                         "requested_seconds": round(requested, 6), "sha256": digest(output)})
    if any(a["seconds"] >= b["seconds"] for a, b in zip(manifest, manifest[1:])):
        raise ValueError(f"Frame timestamps not strictly increasing for {source.name}")
    write_json(directory / "frames.json", {"frames": manifest})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    sources = {r["experience_id"]: Path(r["local_path"]) for r in json.loads((args.pilot / "sources.json").read_text())}
    archive = args.pilot / "ingested/corpus.jsonl"
    if digest(archive) != ARCHIVE_SHA:
        raise ValueError("Archived extraction digest mismatch")
    items = {r["experience_id"]: r for r in map(json.loads, archive.read_text().splitlines())}
    lock_path = ROOT / "results/stage1/pilot-inputs.json"
    locked = {r["experience_id"]: r["local_path"]["sha256"] for r in json.loads(lock_path.read_text())["inputs"]}
    for ident in REVIEW:
        if digest(sources[ident]) != locked[ident] or items[ident]["media"]["media_sha256"] != locked[ident]:
            raise ValueError(f"Source digest mismatch for {ident}")

    args.destination.mkdir(mode=0o700)
    payload = args.destination / "payload"
    payload.mkdir()
    visual = payload / "visual"
    audio = payload / "audio"
    local = args.destination / "local-review"
    for folder in (visual, audio, local):
        folder.mkdir()
    records = []
    for ident in REVIEW:
        item = items[ident]
        extract = item["extraction"]
        provenance = item["provenance"]
        caption = extract["caption"] if ident in CAPTIONS else None
        record = {
            "experience_id": ident, "source_sha256": locked[ident], "credit": CREDITS[ident],
            "license": provenance["license"], "source_url": provenance.get("page_url", provenance["url"]),
            "source_revision": provenance.get("uploaded_timestamp", provenance.get("published_at")),
            "purpose": "private_diagnostic", "training_allowed_for_study": False,
            "caption": caption, "subtitles": [], "ocr": extract["ocr"],
            "asr": extract["asr"] if ident in AUDIO else None,
            "asr_status": ("permitted_archive" if ident in AUDIO else
                           "not_permitted" if item["media"]["has_audio"] else "not_present"),
        }
        if extract["subtitles"] or item["media"]["has_embedded_subtitles"]:
            raise ValueError(f"Unexpected subtitle data for {ident}")
        records.append(record)
        extract_frames(sources[ident], item, (visual if ident in VISUAL else local) / ident)
        if ident in VISUAL:
            chunks = ([f"Caption: {caption}"] if caption else [])
            chunks += [f"OCR at {entry['first_seen_s']:.3f}s: {entry['text']}" for entry in extract["ocr"]["items"]]
            write_json(visual / ident / "text.json", {"text": "\n".join(chunks) or "(No cleared extracted text.)"})
        for offset in AUDIO.get(ident, ()):
            target = audio / f"{ident}_{offset:02}.wav"
            ffmpeg("-loglevel", "error", "-ss", offset, "-i", sources[ident], "-t", 4,
                   "-map", "0:a:0", "-vn", "-ac", 1, "-ar", 16000, "-c:a", "pcm_s16le", target)

    write_json(local / "extraction.json", {"archive_sha256": ARCHIVE_SHA, "items": records})
    write_json(payload / "manifest.json", {
        "purpose": "private_diagnostic", "training_allowed": False,
        "visual_order": list(VISUAL), "audio_offsets": AUDIO, "input_lock_sha256": digest(lock_path),
        "provenance": [{key: record[key] for key in (
            "experience_id", "source_sha256", "credit", "license", "source_url", "source_revision",
        )} for record in records],
        "files": {str(path.relative_to(payload)): digest(path) for path in sorted(payload.rglob("*")) if path.is_file()},
    })


if __name__ == "__main__":
    main()
