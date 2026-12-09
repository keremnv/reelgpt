"""Record current public PeerTube metadata claims without downloading media."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

from experiments.gemma.e02.build_matrix import CORPUS
from experiments.phase2.acquire_peertube import get_json
from reelgpt.run import digest, write_json


def inspect(row):
    source = row["provenance"]
    origin = urlsplit(source["url"])
    uid = source["uuid"]
    if origin.scheme != "https" or not origin.hostname:
        return {"id": row["experience_id"], "status": "exact_https_origin_unresolved"}
    url = f"https://{origin.netloc}/api/v1/videos/{uid}"
    try:
        current = get_json(url, timeout=8)
    except HTTPError as failure:
        return {"id": row["experience_id"], "status": f"http_{failure.code}"}
    except (URLError, TimeoutError, ValueError):
        return {"id": row["experience_id"], "status": "unavailable_or_invalid_metadata"}
    licence = current.get("licence") or {}
    current_uuid_matches = current.get("uuid") == uid
    return {
        "id": row["experience_id"], "status": "metadata_observed",
        "published_host_differs_from_acquisition": origin.netloc != source["instance"],
        "uuid_matches": current_uuid_matches,
        "licence_label": licence.get("label"), "licence_id": licence.get("id"),
        "label_matches_archive": licence.get("label") == source["license"],
        "id_matches_archive": licence.get("id") == source["license_id"],
        "download_enabled": current.get("downloadEnabled"),
        "visibility_label": (current.get("privacy") or {}).get("label"),
    }


def check(corpus, output):
    source = corpus / "corpus.jsonl"
    manifest = json.loads((corpus / "manifest.json").read_text())
    if digest(source) != manifest["corpus_sha256"]:
        raise ValueError("Unexpected archive digest")
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    with ThreadPoolExecutor(max_workers=6) as pool:
        records = list(pool.map(inspect, rows))
    write_json(output, {
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": digest(source),
        "method": "Read public metadata at the recorded origin and UUID once. Evidence covers claimed metadata.",
        "counts": dict(Counter(row["status"] for row in records)), "records": records,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    args = parser.parse_args()
    check(args.corpus, args.output)
