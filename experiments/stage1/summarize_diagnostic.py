"""Produce a publishable metrics record from a checksum-verified private run."""

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from reelgpt.run import digest, write_json


def load(path):
    return json.loads(path.read_text())


def stamp(path):
    return datetime.fromisoformat(path.read_text().strip().replace("Z", "+00:00"))


def fleet_record(run):
    records = run / "collected"
    checksum_path = records / "output.sha256"
    checksums = {}
    for line in checksum_path.read_text().splitlines():
        value, filename = line.split(maxsplit=1)
        path = records / filename
        if digest(path) != value:
            raise ValueError(f"Output checksum mismatch for {filename}")
        checksums[filename] = value

    cleanup = load(run / "cleanup-inventory.json")
    if any(cleanup.values()):
        raise ValueError("Run did not pass AWS cleanup verification")
    launched = stamp(run / "launch-time.txt")
    delete_started = stamp(run / "cleanup-start.txt")
    fleet_deleted = stamp(run / "deletion-time.txt")
    terminated = stamp(run / "termination-verified.txt")
    # Explicit termination can follow a successful Fleet deletion response.
    response = run / "instance-termination.json"
    ec2_end = fleet_deleted
    if response.is_file():
        states = {row["CurrentState"]["Name"] for row in load(response)["TerminatingInstances"]}
        ec2_end = (datetime.fromtimestamp(response.stat().st_mtime, tz=timezone.utc)
                   if states and states <= {"shutting-down", "terminated"} else terminated)
    host_seconds = round((ec2_end - launched).total_seconds())
    inventory_time = datetime.fromtimestamp((run / "cleanup-inventory.json").stat().st_mtime, tz=timezone.utc)
    resource_seconds = round((inventory_time - launched).total_seconds())
    first_running = stamp(run / "first-running-observed.txt")
    running_seconds_lower = max(60, round((delete_started - first_running).total_seconds()))
    study_cost = {
        "ec2_upper_usd": round(max(60, host_seconds) * 0.8048 / 3600, 6),
        "ipv4_upper_usd": round(resource_seconds * 0.005 / 3600, 6),
        "gp3_upper_usd": round(max(60, resource_seconds) * 60 * 0.08 / (730 * 3600), 6),
    }
    return {
        "placement": load(run / "instance-shape.json"),
        "ec2_launch_utc": launched.isoformat(), "cleanup_started_utc": delete_started.isoformat(),
        "fleet_delete_response_utc": fleet_deleted.isoformat(), "termination_verified_utc": terminated.isoformat(),
        "ec2_metering_upper_end_utc": ec2_end.isoformat(),
        "cleanup": cleanup, "ec2_upper_seconds": host_seconds, "ec2_lower_seconds": running_seconds_lower,
        "resource_upper_seconds": resource_seconds, "first_running_observed_utc": first_running.isoformat(),
        "host_rate_usd_hour": 0.8048, "components": study_cost,
        "host_upper_usd": round(sum(study_cost.values()), 6),
        "verification_files": len(checksums), "verification_bytes": sum((records / name).stat().st_size for name in checksums),
        "output_file_counts": dict(Counter(Path(name).suffix for name in checksums)),
        "private_output_manifest_sha256": digest(checksum_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run = args.private_run
    outputs = run / "collected/results"
    visual = load(outputs / "visual/visual.json")["rows"]
    audio_result = load(outputs / "audio/audio.json")
    recovery = load(outputs / "recovery/summary.json")
    if not all(recovery["checks"].values()):
        raise ValueError("Run did not pass recovery verification")
    write_json(args.output, {
        "source_revision": (outputs / "source-revision").read_text().strip(),
        "worker_image_id": (outputs / "image-id.txt").read_text().strip(),
        "pinned_gpu": (outputs / "gpu.csv").read_text().strip(),
        "package_sha256": digest(outputs / "python-versions.txt"),
        "bundle_hashes": dict((name, value) for value, name in
                              (line.split(maxsplit=1) for line in (outputs / "bundle.sha256").read_text().splitlines())),
        "visual": {
            "execution": load(outputs / "visual/execution.json"),
            "cases": [{**{k: row[k] for k in ("id", "frames", "frame_indices", "timestamps", "prompt_sha256",
                                              "processor_seconds", "visual_tokens", "grid_thw", "input_tokens", "metrics", "dtype")},
                       "generated_tokens": len(row["generated_token_ids"])} for row in visual],
        },
        "audio": {
            "execution": load(outputs / "audio/execution.json"),
            "windows": audio_result["rows"], "similarities": audio_result["similarities"],
        },
        "recovery": {
            "checks": recovery["checks"], "steps": recovery["steps"],
            "supervised_tokens": recovery["supervised_tokens"],
            "phase_seconds": {mode: row["seconds"] for mode, row in recovery["results"].items()},
            "phase_gpu_allocated_bytes": {mode: row["gpu_allocated_bytes"] for mode, row in recovery["results"].items()},
        },
        "cloud": fleet_record(run),
    })


if __name__ == "__main__":
    main()
