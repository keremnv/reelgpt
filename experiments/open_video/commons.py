"""Capture exact Commons page and file provenance for the historical 107."""
import argparse
import json
from pathlib import Path
import time

from experiments.longitudinal.acquire_wikimedia import get_json
from reelgpt.run import digest, write_json

ARCHIVE = Path("corpora/video-ingested/corpus.jsonl")


def capture(output):
    rows = [json.loads(line) for line in ARCHIVE.read_text().splitlines()]
    lock = json.loads(ARCHIVE.with_name("manifest.json").read_text())
    if digest(ARCHIVE) != lock["corpus_sha256"]:
        raise ValueError("Wikimedia archive digest changed")
    records = []
    for start in range(0, len(rows), 12):
        subset = rows[start:start + 12]
        response = get_json({
            "action": "query", "format": "json", "formatversion": "2", "redirects": "1",
            "titles": "|".join(row["provenance"]["title"] for row in subset),
            "prop": "imageinfo|revisions", "iiprop": "url|size|mime|timestamp|sha1|extmetadata",
            "rvprop": "ids|timestamp|content", "rvslots": "main",
        })["query"]
        aliases = {row["from"]: row["to"] for key in ("normalized", "redirects") for row in response.get(key, [])}
        pages = {p["title"]: p for p in response["pages"]}
        for row in subset:
            title = row["provenance"]["title"]
            while title in aliases:
                title = aliases[title]
            records.append({"id": row["experience_id"], "page": pages[title]})
        time.sleep(0.35)
    write_json(output, {"archive_sha256": digest(ARCHIVE), "records": records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    capture(parser.parse_args().output)
