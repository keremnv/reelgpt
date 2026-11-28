"""Print a compact history of saved Qwen experiment runs."""

import argparse
import json
from pathlib import Path


def read(run, name):
    return json.loads((run / name).read_text())


def summary(run):
    config = read(run, "config.json")
    manifest = read(run, "manifest.json")
    metrics = read(run, "metrics.json")
    evaluation = read(run, "evaluation.json")
    result = read(run, "result.json")
    return {
        "run": run.name,
        "parent_run": config.get("parent_run"),
        "source_revision": manifest["source_revision"],
        "base": config["base"],
        "seed": config["seed"],
        "settings": config["settings"],
        "inputs_sha256": manifest["inputs_sha256"],
        "adapter_sha256": metrics["adapter_sha256"],
        "frozen_base_sha256": metrics["frozen_after_sha256"],
        "loss": metrics["loss"],
        "trainable_parameters": metrics["trainable_parameters"],
        "training_seconds": metrics["training_seconds"],
        "training_peak_cuda_allocated_bytes": metrics["training_peak_cuda_allocated_bytes"],
        "process_peak_rss_kib": metrics["process_peak_rss_kib"],
        "estimated_workload_usd": result["estimated_workload_usd"],
        "probe_max_absolute_logit_delta": evaluation["probe_max_absolute_logit_delta"],
        "replies": evaluation.get("replies", []),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([summary(path) for path in args.run], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
