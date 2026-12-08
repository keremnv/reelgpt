"""Freeze the precise AMI block reversal and verify the chronological reference."""

import argparse
from itertools import accumulate, groupby
import json
from pathlib import Path
import shutil

from experiments.ami.run import CHECKPOINTS, PROBES, SEEDS, read_bundle
from reelgpt.run import digest, write_json

ROOT = Path(__file__).resolve().parents[3]
SUBSET = Path(__file__).with_name("subset.json")
BASELINE_RESULT = ROOT / "results/ami/run-metrics.json"
TOKENS_PER_SEED = 39287


def reverse_blocks(schedule):
    blocks = [(meeting, list(rows)) for meeting, rows in groupby(schedule, key=lambda row: row["phase"])]
    if len({name for name, _ in blocks}) != len(blocks):
        raise ValueError("Original schedule has noncontiguous meeting blocks")
    if len({row["experience_id"] for row in schedule}) != len(schedule):
        raise ValueError("Original schedule has duplicate experiences")
    result = [dict(row, exposure_index=i) for i, row in enumerate(
        (row for _, block in reversed(blocks) for row in block), 1
    )]
    verify_reversal(schedule, result)
    return result


def without_position(row):
    return {k: v for k, v in row.items() if k != "exposure_index"}


def verify_reversal(original, reversed_rows):
    if len(original) != len(reversed_rows):
        raise ValueError("Exposure count changed")
    canonical = lambda rows: {r["experience_id"]: without_position(r) for r in rows}
    if len(canonical(original)) != len(original) or len(canonical(reversed_rows)) != len(reversed_rows):
        raise ValueError("Duplicate exposure")
    if canonical(original) != canonical(reversed_rows):
        raise ValueError("Reversal changed the exposure records")
    if [r["exposure_index"] for r in reversed_rows] != list(range(1, len(original) + 1)):
        raise ValueError("Reversed exposure ordinals are not consecutive")
    def blocks(rows):
        return [(meeting, [row["experience_id"] for row in block])
                for meeting, block in groupby(rows, key=lambda row: row["phase"])]
    if blocks(reversed_rows) != list(reversed(blocks(original))):
        raise ValueError("Meeting block order or within-meeting order changed")


def cumulative(schedule):
    return [0, *accumulate(row["target_tokens"] + 1 for row in schedule)]


def pairing(original, reversed_rows, checkpoints=CHECKPOINTS):
    forward, reverse = cumulative(original), cumulative(reversed_rows)
    pairs = []
    for exposure in checkpoints:
        target = forward[exposure]
        closest = min(range(1, len(reverse)), key=lambda i: (abs(reverse[i] - target), i))
        pairs.append({
            "original_exposure": exposure, "original_tokens": target,
            "reversed_nominal_tokens": reverse[exposure], "reversed_matched_exposure": closest,
            "reversed_matched_tokens": reverse[closest], "token_difference": reverse[closest] - target,
        })
    return pairs


def verify_reference(reference, baseline):
    expected = {}
    checksum = reference / "output.sha256"
    if digest(checksum) != baseline["cloud"]["private_output_manifest_sha256"]:
        raise ValueError("Original worker artifact manifest does not match the committed evidence")
    for line in checksum.read_text().splitlines():
        value, path = line.split(maxsplit=1)
        expected[path] = value
    files = ["results/base/manifest.json", "results/base/observations.json"]
    for seed in SEEDS:
        for row in baseline["seeds"][f"seed-{seed}"]["snapshots"]:
            prefix = f"results/seed-{seed}/snapshot-{row['exposure']}"
            for name, key in (("adapter_model.safetensors", "adapter_sha256"), ("optimizer.pt", "optimizer_sha256")):
                filename = f"{prefix}/{name}"
                if expected[filename] != row[key] or digest(reference / filename) != row[key]:
                    raise ValueError(f"Original checkpoint integrity failure for {filename}")
            files += [f"{prefix}/adapter_config.json", f"{prefix}/adapter_model.safetensors"]
    for name in files:
        if digest(reference / name) != expected[name]:
            raise ValueError(f"Original artifact checksum mismatch for {name}")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_payload", type=Path)
    parser.add_argument("original_results", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("public_manifest", type=Path)
    args = parser.parse_args()
    baseline = json.loads(BASELINE_RESULT.read_text())
    if digest(args.original_payload / "manifest.json") != baseline["input_manifest_sha256"]:
        raise ValueError("Original bundle does not match the completed AMI experiment")
    if digest(PROBES) != baseline["probes_sha256"]:
        raise ValueError("Original evaluation prompts changed")
    manifest, original, _ = read_bundle(args.original_payload)
    reverse = reverse_blocks(original)
    counts = cumulative(original)
    if len(reverse) != 320 or counts[-1] != TOKENS_PER_SEED or cumulative(reverse)[-1] != counts[-1]:
        raise ValueError("Expected 320 experiences and 39,287 supervised tokens")
    reference_files = verify_reference(args.original_results, baseline)
    spec = json.loads(SUBSET.read_text())
    all_ids = {r["id"] for group, rows in json.loads(PROBES.read_text())["prompts"].items()
               if group != "vocabulary_probes" for r in rows}
    if len(set(spec["prompt_ids"])) != 32 or not set(spec["prompt_ids"]) <= all_ids or spec["limits"] != [64, 256]:
        raise ValueError("Invalid paired subset")
    args.destination.mkdir(mode=0o700)
    payload = args.destination / "reversed"
    payload.mkdir()
    write_json(payload / "schedule.json", reverse)
    shutil.copyfile(args.original_payload / "heldout.json", payload / "heldout.json")
    write_json(payload / "manifest.json", {
        **manifest, "order": "reverse order of the original meeting blocks, original within-block order",
        "original_manifest_sha256": baseline["input_manifest_sha256"],
        "files": {name: digest(payload / name) for name in manifest["files"]},
    })
    for name in reference_files:
        path = args.destination / "reference" / name.removeprefix("results/")
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.original_results / name, path)
    original_order = {row["experience_id"]: row["exposure_index"] for row in original}
    reverse_counts = cumulative(reverse)
    proof = {
        "study": "ami-meeting-order-reversal",
        "original_schedule_sha256": manifest["files"]["schedule.json"],
        "reversed_schedule_sha256": digest(payload / "schedule.json"),
        "reversed_manifest_sha256": digest(payload / "manifest.json"),
        "heldout_sha256": manifest["files"]["heldout.json"],
        "probes_sha256": digest(PROBES), "subset_sha256": digest(SUBSET),
        "windows": len(reverse), "supervised_tokens_per_seed": reverse_counts[-1],
        "matching_verified": True, "pairs": pairing(original, reverse),
        "meetings": [name for name, _ in groupby(reverse, key=lambda row: row["phase"])],
        "order": [{"id": row["experience_id"], "meeting": row["phase"],
                   "original_exposure": original_order[row["experience_id"]],
                   "reversed_exposure": row["exposure_index"], "start_s": row["start_s"],
                   "target_tokens": row["target_tokens"], "supervised_tokens_cumulative": reverse_counts[row["exposure_index"]]}
                  for row in reverse],
    }
    write_json(args.destination / "manifest.json", {
        "proof": proof, "files": {str(path.relative_to(args.destination)): digest(path)
                                    for path in sorted(args.destination.rglob("*")) if path.is_file()},
    })
    write_json(args.public_manifest, proof)


if __name__ == "__main__":
    main()
