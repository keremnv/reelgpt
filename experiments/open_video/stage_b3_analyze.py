"""Build private blind packets before scoring the paired B.3 workers."""

import argparse
from pathlib import Path

from experiments.open_video.stage_b2_analyze import analyze, read_json, PROTOCOL
from experiments.open_video.stage_b3 import make_manifest
from reelgpt.run import digest


def run(root, out, phase):
    workers = {}
    protocol = read_json(PROTOCOL)
    budget = protocol["aws_budget"]
    types = set()
    plans = {}
    for theme in ("food", "scitech"):
        for seed in (42, 43):
            name = f"{theme}-s{seed}"
            payload = root / f"stage-b3-payload-{name}"
            manifest = make_manifest(payload / "source", theme, seed)
            paths = [p for p in root.glob(f"stage-b3-run-{name}*")
                     if (p / "collected/results/completed.json").is_file()]
            worker, = paths
            completed = read_json(worker / "collected/results/completed.json")
            plan = manifest["worker_plan"]
            expected = {f"{r['run_id']}-step-{step}" for r in plan["runs"] for step in (32, 64)}
            if (read_json(payload / "manifest.json") != manifest
                    or completed["manifest_sha256"] != digest(payload / "manifest.json")
                    or set(completed["new_1t_states_completed"]) != expected
                    or set(completed["mt_states_completed"]) != expected
                    or completed["unstable_runs"] or not (worker / "termination-verified.txt").exists()):
                raise ValueError(f"Incomplete or mismatched worker {name}")
            checks = (worker / "collected/verification.log").read_text().splitlines()
            if not checks or not all(line.endswith(": OK") for line in checks):
                raise ValueError(f"Artifact verification failed on {name}")
            types.add(read_json(worker / "instance-shape.json")["type"])
            for spec in plan["runs"]:
                report = read_json(worker / "collected/results" / (spec["run_id"] + ".json"))
                if report["status"] != "completed" or report["reached_step"] != 64:
                    raise ValueError(f"Incomplete training on {name}")
                if spec["arm"] == "B5m" and any(
                    state["attn_delta_w_fro"] != 0 for state in report["checkpoint_adapter_norms"].values()
                ):
                    raise ValueError(f"Unexpected B5m attention update on {name}")
            key = f"w{len(workers)+1}"
            workers[key] = worker
            plans[key] = plan

    instance_type, = types
    budget["instance_type"] = instance_type
    budget["combined_list_rate_usd_per_hour"] = {"g6.xlarge": 0.8048, "g6.2xlarge": 0.9776}[instance_type]
    protocol = dict(manifest["protocol"], workers=plans, aws_budget=budget)
    return analyze(
        workers, None, root / "stage-a2-run/collected/results", root / "stage-b1-complete/results",
        root, out / "summary.json", out / "execution-receipt.json", root / "stage-b3-review",
        phase=phase, protocol=protocol, base_eval_dir=root / "stage-b2-run-w1/collected/results/evaluation",
        contrasts=[("B5m_vs_B5u_add_attention", "B5m", "B5u")],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("blind", "full"), default="blind")
    run(Path(".local/open-video"), Path("results/open-video/stage-b3"), parser.parse_args().phase)
