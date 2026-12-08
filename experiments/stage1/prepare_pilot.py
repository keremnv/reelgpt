"""Select and verify a fixed, content-blind sample of the retained video inputs."""

import argparse
import json
from pathlib import Path

from reelgpt.ingest import sha256_text
from reelgpt.run import digest, write_json

POOLS = {"phase2-peertube": 24, "overnight-media": 16}
SEED = "reelgpt-stage1-2026-12-08"
FAILURES = Path("corpora/phase2/peertube-ingested/stage-errors.json")


def prepare(retained_root: Path) -> tuple[list[dict], dict]:
    sources = []
    lock = {"seed": SEED, "source_manifests": {}, "inputs": []}
    failures = {r["experience_id"] for r in json.loads(FAILURES.read_text())}
    for pool, count in POOLS.items():
        manifest = retained_root / pool / "sources.json"
        lock["source_manifests"][pool] = digest(manifest)
        rows = json.loads(manifest.read_text(encoding="utf-8"))
        if pool == "phase2-peertube":
            rows = [
                r for r in rows
                if r["provenance"].get("download_enabled") is True
                and r["provenance"].get("license_id") in {1, 2, 7}
            ]
        else:
            rows = [
                r for r in rows
                if r["provenance"]["license"].startswith(("CC BY ", "CC BY-SA ", "CC0", "Public domain"))
            ]
        ordered = sorted(rows, key=lambda r: sha256_text(f"{SEED}:{r['experience_id']}"))
        sample = [r for r in ordered if r["experience_id"] not in failures][:count]
        if len(sample) != count:
            raise ValueError(f"Insufficient eligible descriptors in {manifest}")
        controls = [r for r in ordered if r["experience_id"] in failures]
        for row in sample + controls:
            entry = {
                "experience_id": row["experience_id"],
                "pool": pool,
                "role": "known_corrupt_control" if row in controls else "pilot",
            }
            source = dict(row)
            for channel in ("local_path", "subtitle_path"):
                if row.get(channel):
                    path = (manifest.parent / row[channel]).resolve()
                    entry[channel] = {"path": row[channel], "sha256": digest(path)}
                    source[channel] = str(path)
            sources.append(source)
            lock["inputs"].append(entry)
    return sources, lock


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--retained-root", type=Path, default=Path(".local"))
    parser.add_argument("--verify-lock", type=Path)
    args = parser.parse_args()
    sources, lock = prepare(args.retained_root)
    if args.verify_lock and lock != json.loads(args.verify_lock.read_text(encoding="utf-8")):
        raise SystemExit("Retained inputs differ from the pinned pilot.")
    args.output_dir.mkdir(parents=True)
    write_json(args.output_dir / "sources.json", sources)
    write_json(args.output_dir / "input-lock.json", lock)


if __name__ == "__main__":
    main()
