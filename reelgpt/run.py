"""Snapshot experiment inputs and run a workload in a unique output directory."""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import time
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run(root, run_id, config_path, inputs, command):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", run_id):
        raise ValueError("Run ID must be 1–80 letters, digits, underscores or hyphens")
    names = [path.name for path in inputs]
    if len(set(names)) != len(names):
        raise ValueError("Input basenames must be unique")
    config = json.loads(config_path.read_text())
    rate = float(config["hardware"]["hourly_usd"])
    if rate < 0 or not math.isfinite(rate):
        raise ValueError("hourly_usd must be finite and non-negative")
    if not all(config["base"][key] for key in ("id", "revision")):
        raise ValueError("Record the base identifier and immutable revision")
    if type(config["seed"]) is not int:
        raise ValueError("seed must be an integer")

    output = (root / run_id).resolve()
    output.mkdir(parents=True)
    artifacts = output / "inputs"
    artifacts.mkdir()
    write_json(output / "config.json", config)
    for path in inputs:
        shutil.copyfile(path, artifacts / path.name)
    lock = Path(__file__).resolve().parents[1] / "uv.lock"
    write_json(output / "manifest.json", {
        "inputs_sha256": {name: digest(artifacts / name) for name in names},
        "config_sha256": digest(output / "config.json"),
        "lock_sha256": digest(lock),
        "command": command,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "source_revision": os.getenv("REELGPT_SOURCE_REVISION"),
        "batch_job_id": os.getenv("AWS_BATCH_JOB_ID"),
    })

    started = time.monotonic()
    exit_code = None
    try:
        exit_code = subprocess.call(command, env=os.environ | {"REELGPT_RUN": str(output)})
    finally:
        seconds = time.monotonic() - started
        write_json(output / "result.json", {
            "exit_code": exit_code,
            "workload_seconds": seconds,
            "estimated_workload_usd": rate * seconds / 3600,
        })
    return exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--id", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input", action="append", type=Path, default=[])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("provide a workload command after --")
    return run(args.root, args.id, args.config, args.input, command)


if __name__ == "__main__":
    raise SystemExit(main())
