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
    stop_record = run / "shutdown-observed.json"
    launched = stamp(run / "launch-time.txt")
    placement = read_json(run / "instance-shape.json")
    if placement["type"] != "g6.xlarge":
        raise ValueError(f"Unexpected placement for {run.name}")
    if stop_record.exists():
        stop = read_json(stop_record)
        reason = re.fullmatch(r"User initiated \((.+) GMT\)", stop["reason"])
        if stop["state"] != "terminated" or reason is None or datetime.fromisoformat(stop["launch"]) != launched:
            raise ValueError(f"Unexpected shutdown evidence for {run.name}")
        shutting_down = datetime.strptime(reason.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        compute_bound_source = "EC2 state transition"
    else:
        events = read_json(run / "aws-closure-evidence.json")["inventory"]["lifecycle_events"]
        if launched not in [datetime.fromisoformat(r["at"]) for r in events if r["event"] == "RunInstances"]:
            raise ValueError(f"CloudTrail launch differs for {run.name}")
        shutting_down = max(datetime.fromisoformat(r["at"]) for r in events if r["event"] == "TerminateInstances")
        compute_bound_source = "Latest CloudTrail TerminateInstances event, with verified termination"
    reconciled = datetime.fromtimestamp(inventory.stat().st_mtime, timezone.utc).replace(microsecond=0)
    compute_s = int((shutting_down - launched).total_seconds())
    resources_s = int((reconciled - launched).total_seconds())
    compute = HOST_RATE * max(60, compute_s) / 3600
    ipv4 = IP_RATE * max(60, resources_s) / 3600
    gp3 = GP3_MONTH_RATE * GP3_GIB * max(60, resources_s) / (MONTH_HOURS * 3600)
    source = run / "collected/results/source-revision"
    return {
        "run": run.name, "availability_zone": placement["az"], "instance_type": placement["type"],
        "source_revision": (source if source.is_file() else run / "source-revision").read_text().strip(),
        "request_utc": stamp(run / "request-time.txt").isoformat(),
        "launch_utc": launched.isoformat(), "compute_metering_upper_end_utc": shutting_down.isoformat(),
        "compute_bound_source": compute_bound_source,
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
    closure = read_json(runs[-1] / "aws-closure-evidence.json")
    inventory = closure["inventory"]
    if (inventory["instances"] or any(inventory[key] for key in ("volumes", "keys", "groups", "templates"))
            or len(inventory["fleets"]) != len(attempts)
            or any(r["state"] != "deleted" or r["capacity"] for r in inventory["fleets"])):
        raise ValueError("Post-run AWS inventory differs from the verified cleanup")
    write_json(output, {
        "region": "us-east-1",
        "rates_usd": {"ec2_hourly": float(HOST_RATE), "public_ipv4_hourly": float(IP_RATE),
                      "gp3_per_gib_month": float(GP3_MONTH_RATE), "gp3_gib": GP3_GIB,
                      "estimated_hours_per_month": MONTH_HOURS},
        "aws_price_list_sku": "TPKUC6XYSUQ3VFK2",
        "attempts": attempts,
        "post_run_aws_verification": closure,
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
