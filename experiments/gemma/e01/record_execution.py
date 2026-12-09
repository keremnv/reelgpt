"""Reconcile verified E01 attempts and a private artifact archive at AWS list rates."""

import argparse
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
import re

from experiments.gemma.validate import read_json
from reelgpt.run import digest, write_json

HOST_RATE = Decimal("0.8048")
IP_RATE = Decimal("0.005")
GP3_GIB = 60
GP3_MONTH_RATE = Decimal("0.08")
MONTH_HOURS = 730


def stamp(path):
    return datetime.fromisoformat(path.read_text().strip())


def attempt(run):
    inventory = run / "cleanup-inventory.json"
    cleanup = read_json(inventory)
    if any(cleanup.values()):
        raise ValueError(f"AWS cleanup incomplete for {run.name}")
    verified = {}
    output_manifest = run / "collected/output.sha256"
    if output_manifest.exists():
        for line in output_manifest.read_text().splitlines():
            expected, name = line.split(maxsplit=1)
            if digest(run / "collected" / name) != expected:
                raise ValueError(f"Retrieved checksum differs for {name}")
            verified[name] = expected
    stop = read_json(run / "shutdown-observed.json")
    if stop["state"] != "terminated" or stop["type"] != "g6.xlarge":
        raise ValueError(f"Unexpected shutdown evidence for {run.name}")
    reason = re.fullmatch(r"User initiated \((.+) GMT\)", stop["reason"])
    if reason is None:
        raise ValueError("EC2 state transition has no reported shutdown time")
    launched = datetime.fromisoformat(stop["launch"])
    shutting_down = datetime.strptime(reason.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    reconciled = datetime.fromtimestamp(inventory.stat().st_mtime, timezone.utc).replace(microsecond=0)
    compute_s = int((shutting_down - launched).total_seconds())
    resources_s = int((reconciled - launched).total_seconds())
    compute = HOST_RATE * max(60, compute_s) / 3600
    ipv4 = IP_RATE * max(60, resources_s) / 3600
    gp3 = GP3_MONTH_RATE * GP3_GIB * max(60, resources_s) / (MONTH_HOURS * 3600)
    source = run / "collected/results/source-revision"
    return {
        "run": run.name, "availability_zone": stop["az"], "instance_type": stop["type"],
        "source_revision": (source if source.is_file() else run / "source-revision").read_text().strip(),
        "request_utc": stamp(run / "request-time.txt").isoformat(),
        "launch_utc": launched.isoformat(), "shutting_down_utc": shutting_down.isoformat(),
        "termination_verified_utc": stamp(run / "termination-verified.txt").isoformat(),
        "inventory_verified_utc": reconciled.isoformat(), "force_requested": (run / "force-termination.json").exists(),
        "launch_to_shutdown_seconds": compute_s, "resource_lifetime_upper_seconds": resources_s,
        "cleanup": cleanup,
        "list_rate_estimate_usd": {key: round(float(value), 6) for key, value in
                                   {"ec2": compute, "gp3": gp3, "ipv4": ipv4, "total": compute + gp3 + ipv4}.items()},
        "verified_worker_output_files": len(verified),
        "worker_output_manifest_sha256": digest(output_manifest) if output_manifest.exists() else None,
    }


def record(runs, archive, output):
    attempts = [attempt(path) for path in runs]
    write_json(output, {
        "region": "us-east-1",
        "rates_usd": {"ec2_hourly": float(HOST_RATE), "public_ipv4_hourly": float(IP_RATE),
                      "gp3_per_gib_month": float(GP3_MONTH_RATE), "gp3_gib": GP3_GIB,
                      "estimated_hours_per_month": MONTH_HOURS},
        "aws_price_list_sku": "TPKUC6XYSUQ3VFK2",
        "attempts": attempts,
        "total_estimated_host_usd": round(sum(r["list_rate_estimate_usd"]["total"] for r in attempts), 6),
        "archive": {"path": str(archive), "bytes": archive.stat().st_size, "sha256": digest(archive)},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    record(args.runs, args.archive, args.output)
