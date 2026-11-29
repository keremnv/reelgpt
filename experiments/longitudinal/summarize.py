"""Generate a compact machine-readable summary across all completed longitudinal GPU reports."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any


def conv_degenerate_count(obs: dict[str, Any]) -> tuple[int, int]:
    """Count degenerate replies on sentence-expected prompts (excluding 2-word nickname & short-title probes)."""
    count, total = 0, 0
    for g in (
        "ordinary_conversation",
        "unrelated_questions",
        "related_video_topics",
        "topic_early_coffee",
        "topic_recent_guitar",
        "heldout_paraphrases_and_comparison",
    ):
        for row in obs["groups"][g]:
            if row["id"] == "unr-06":
                continue
            total += 1
            words = row["reply"].split()
            uniq = len(set(w.lower() for w in words)) / max(1, len(words))
            if len(words) <= 2 or (len(words) >= 8 and uniq < 0.35):
                count += 1
    return count, total


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    res_dir = root / "results/longitudinal"
    matrix = json.loads((res_dir / "matrix.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []

    for entry in matrix["runs"]:
        rid = entry["run_id"]
        path = res_dir / "reports" / f"{rid}.json"
        if not path.is_file():
            rows.append({"run_id": rid, "tier": entry["tier"], "status": "incomplete"})
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        m, c = d["manifest"], d["complete"]
        steps = [s for s in d["steps"] if not s["skipped_textless"]]
        last_cp = d["checkpoints"][-1]
        last_obs = d["observations"][-1]
        deg, tot = conv_degenerate_count(last_obs)
        og = last_cp["overall_greedy"]
        rows.append({
            "run_id": rid,
            "tier": entry["tier"],
            "group": entry["group"],
            "status": "completed" if c.get("frozen_unchanged") else "failed_frozen_check",
            "backbone": m["backbone"],
            "objective": m["objective"],
            "lr": m["learning_rate"],
            "seed": m["seed"],
            "exposures": last_cp["exposure"],
            "unique_experiences": m["unique_experiences_scheduled"],
            "deliberate_repeats": m["deliberate_repeats_scheduled"],
            "elapsed_seconds": c["elapsed_seconds"],
            "median_step_ms": round(median(s["seconds"] for s in steps) * 1000, 2) if steps else 0.0,
            "peak_cuda_gib": round(max(s["peak_cuda_bytes"] for s in steps) / (1024**3), 3) if steps else 0.0,
            "final_eos_rate": og["eos_termination_rate"],
            "final_mean_words": og["mean_reply_words"],
            "final_bigram_repeat": og["mean_bigram_repeat_rate"],
            "final_conv_degenerate": f"{deg}/{tot}",
            "final_replies_changed": og.get("exact_replies_changed", 0),
            "final_jaccard_change": og.get("mean_jaccard_change_from_base", 0.0),
            "final_assoc_contrast_change": last_cp.get("assoc_contrast_change"),
            "final_topic_anchor_change": last_cp.get("topic_anchor_logp_change"),
            "final_adapter_sha256": c.get("final_adapter_sha256"),
        })

    out = {
        "total_planned": len(matrix["runs"]),
        "completed": sum(1 for r in rows if r["status"] == "completed"),
        "incomplete": sum(1 for r in rows if r["status"] != "completed"),
        "runs": rows,
    }
    (res_dir / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote summary.json: {out['completed']}/{out['total_planned']} completed")


if __name__ == "__main__":
    main()
