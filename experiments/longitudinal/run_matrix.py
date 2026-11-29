"""Resumable sequential orchestrator for the overnight longitudinal experimental matrix."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def is_run_complete(run_dir: Path) -> bool:
    comp = run_dir / "complete.json"
    rep = run_dir / "report.json"
    if not (comp.is_file() and rep.is_file()):
        return False
    try:
        data = json.loads(comp.read_text(encoding="utf-8"))
        return bool(data.get("frozen_unchanged"))
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix_json", type=Path)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--tiers", help="Optional comma-separated tier filter (e.g. tier0,tier1_sweep)")
    parser.add_argument("--run-ids", help="Optional comma-separated run_id filter (e.g. pilot runs)")
    parser.add_argument("--eval-batch-size", type=int, default=24)
    parser.add_argument("--max-target-tokens", type=int, default=256)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()

    matrix = json.loads(args.matrix_json.read_text(encoding="utf-8"))
    matrix_dir = args.matrix_json.resolve().parent
    args.results_dir.mkdir(parents=True, exist_ok=True)

    tier_filter = {t.strip() for t in args.tiers.split(",") if t.strip()} if args.tiers else None
    id_filter = {r.strip() for r in args.run_ids.split(",") if r.strip()} if args.run_ids else None

    selected: list[dict[str, Any]] = []
    for run in matrix["runs"]:
        if tier_filter and run["tier"] not in tier_filter:
            continue
        if id_filter and run["run_id"] not in id_filter:
            continue
        selected.append(run)

    print(f"Running {len(selected)}/{len(matrix['runs'])} runs into {args.results_dir}", flush=True)
    overall_start = time.monotonic()
    completed = 0
    skipped = 0
    failed: list[str] = []

    for idx, run in enumerate(selected, 1):
        run_id = run["run_id"]
        out_dir = args.results_dir / run_id
        if is_run_complete(out_dir):
            skipped += 1
            print(f"[{idx}/{len(selected)}] SKIP (already complete): {run_id}", flush=True)
            continue

        sched_path = matrix_dir / run["schedule_file"]
        cmd = [
            sys.executable,
            "-m",
            "experiments.longitudinal.train_eval",
            str(sched_path),
            str(out_dir),
            "--run-id",
            run_id,
            "--backbone",
            run["backbone"],
            "--objective",
            run["objective"],
            "--lr",
            str(run["lr"]),
            "--seed",
            str(run["seed"]),
            "--checkpoints",
            ",".join(map(str, run["checkpoints"])),
            "--device",
            args.device,
            "--dtype",
            args.dtype,
            "--session-policy",
            run.get("session_policy", "continuous"),
            "--eval-batch-size",
            str(args.eval_batch_size),
            "--max-target-tokens",
            str(args.max_target_tokens),
        ]
        if run.get("session_boundaries"):
            cmd.extend(["--session-boundaries", ",".join(map(str, run["session_boundaries"]))])
        if run.get("baseline_run"):
            base_dir = args.results_dir / run["baseline_run"]
            if is_run_complete(base_dir):
                cmd.extend(["--baseline", str(base_dir)])
        if args.allow_download:
            cmd.append("--allow-download")

        t0 = time.monotonic()
        print(f"[{idx}/{len(selected)}] START {run_id} ({run['tier']}, {run['backbone']}, {run['objective']}, lr={run['lr']}, exp={run['exposures']})", flush=True)
        proc = subprocess.run(cmd, check=False)
        dt = time.monotonic() - t0
        if proc.returncode == 0 and is_run_complete(out_dir):
            completed += 1
            # Copy flat summary report into results_dir/reports/<run_id>.json for easy incremental sync.
            reports_dir = args.results_dir / "reports"
            reports_dir.mkdir(exist_ok=True)
            (reports_dir / f"{run_id}.json").write_bytes((out_dir / "report.json").read_bytes())
            print(f"[{idx}/{len(selected)}] OK {run_id} in {dt:.1f}s (elapsed {time.monotonic()-overall_start:.0f}s)", flush=True)
        else:
            failed.append(run_id)
            print(f"[{idx}/{len(selected)}] FAILED {run_id} (rc={proc.returncode}) after {dt:.1f}s", flush=True)

    summary = {
        "selected": len(selected),
        "completed": completed,
        "skipped": skipped,
        "failed": failed,
        "elapsed_seconds": round(time.monotonic() - overall_start, 2),
    }
    (args.results_dir / "orchestrator-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY:", json.dumps(summary), flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
