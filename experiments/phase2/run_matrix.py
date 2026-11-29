"""Resumable sequential orchestrator for Phase 2 experiments and non-mutating plasticity probes."""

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
        return bool(json.loads(comp.read_text(encoding="utf-8")).get("frozen_unchanged"))
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix_json", type=Path)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--stages", help="Comma-separated stage filter (e.g. stage_a_pilots)")
    parser.add_argument("--run-ids", help="Comma-separated run_id filter")
    parser.add_argument("--eval-batch-size", type=int, default=24)
    parser.add_argument("--max-target-tokens", type=int, default=256)
    args = parser.parse_args()

    matrix = json.loads(args.matrix_json.read_text(encoding="utf-8"))
    matrix_dir = args.matrix_json.resolve().parent
    args.results_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = args.results_dir / "reports"
    reports_dir.mkdir(exist_ok=True)

    stage_filter = {s.strip() for s in args.stages.split(",") if s.strip()} if args.stages else None
    id_filter = {r.strip() for r in args.run_ids.split(",") if r.strip()} if args.run_ids else None

    selected: list[dict[str, Any]] = []
    for run in matrix["runs"]:
        if stage_filter and run["stage"] not in stage_filter:
            continue
        if id_filter and run["run_id"] not in id_filter:
            continue
        selected.append(run)

    print(f"Running {len(selected)}/{len(matrix['runs'])} Phase 2 items into {args.results_dir}", flush=True)
    overall_start = time.monotonic()
    completed, skipped = 0, 0
    failed: list[str] = []

    for idx, run in enumerate(selected, 1):
        run_id = run["run_id"]
        kind = run.get("kind", "run")
        t0 = time.monotonic()

        if kind == "plasticity":
            out_json = reports_dir / f"{run_id}.json"
            if out_json.is_file():
                skipped += 1
                print(f"[{idx}/{len(selected)}] SKIP plasticity (already complete): {run_id}", flush=True)
                continue
            cmd = [
                sys.executable,
                "-m",
                "experiments.phase2.train_eval",
                "plasticity",
                str(out_json),
                "--age-exposure",
                str(run["age_exposure"]),
                "--backbone",
                run["backbone"],
                "--lora-config",
                run["lora_config"],
                "--objective",
                run["objective"],
                "--lr",
                str(run["lr"]),
                "--probe-steps",
                str(run.get("probe_steps", 24)),
                "--seed",
                str(run.get("seed", 777)),
                "--device",
                args.device,
                "--dtype",
                args.dtype,
            ]
            if run.get("parent_run") and run["age_exposure"] > 0:
                snap_dir = args.results_dir / run["parent_run"] / f"snapshot-{run['age_exposure']}"
                cmd.extend(["--snapshot-dir", str(snap_dir)])
            if run.get("fresh_optimizer"):
                cmd.append("--fresh-optimizer")
            print(f"[{idx}/{len(selected)}] START plasticity {run_id}", flush=True)
            proc = subprocess.run(cmd, check=False)
            dt = time.monotonic() - t0
            if proc.returncode == 0 and out_json.is_file():
                completed += 1
                print(f"[{idx}/{len(selected)}] OK {run_id} in {dt:.1f}s", flush=True)
            else:
                failed.append(run_id)
                print(f"[{idx}/{len(selected)}] FAILED {run_id} (rc={proc.returncode})", flush=True)
            continue

        out_dir = args.results_dir / run_id
        if is_run_complete(out_dir):
            skipped += 1
            if not (reports_dir / f"{run_id}.json").is_file():
                (reports_dir / f"{run_id}.json").write_bytes((out_dir / "report.json").read_bytes())
            print(f"[{idx}/{len(selected)}] SKIP (already complete): {run_id}", flush=True)
            continue

        sched_path = matrix_dir / run["schedule_file"]
        cmd = [
            sys.executable,
            "-m",
            "experiments.phase2.train_eval",
            "run",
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
        if run.get("lora_config"):
            cmd.extend(["--lora-config", run["lora_config"]])
        if run.get("session_boundaries"):
            cmd.extend(["--session-boundaries", ",".join(map(str, run["session_boundaries"]))])
        if run.get("save_snapshots_at"):
            cmd.extend(["--save-snapshots-at", ",".join(map(str, run["save_snapshots_at"]))])
        if run.get("baseline_run"):
            base_dir = args.results_dir / run["baseline_run"]
            if is_run_complete(base_dir):
                cmd.extend(["--baseline", str(base_dir)])

        print(f"[{idx}/{len(selected)}] START {run_id} ({run['stage']}, {run['backbone']}, cfg={run.get('lora_config')}, {run['objective']}, lr={run['lr']}, exp={run['exposures']})", flush=True)
        proc = subprocess.run(cmd, check=False)
        dt = time.monotonic() - t0
        if proc.returncode == 0 and is_run_complete(out_dir):
            completed += 1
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
