"""Summarize archived or new paired decodes without publishing generated text."""

import argparse
from pathlib import Path
from statistics import mean, median

from experiments.gemma.e01.prepare import SUBSET
from experiments.gemma.followup.prepare import PROTOCOL
from experiments.gemma.validate import read_json
from experiments.longitudinal.metrics import ngram_repeat_rate, words_of
from reelgpt.run import digest, write_json


def observed_tokens(row):
    length = row["reply_tokens"] + int(row["eos_terminated"])
    tokens = row["generated_token_ids"][:length]
    if len(tokens) != length:
        raise ValueError("Incomplete generated token record")
    return tokens


def terminal_cycles(rows):
    cycles = {}
    for row in rows:
        tokens = observed_tokens(row)[:row["reply_tokens"]]
        period = next((size for size in range(4, min(64, len(tokens) // 3) + 1)
                       if tokens[-size:] == tokens[-2 * size:-size] == tokens[-3 * size:-2 * size]), None)
        if period is not None:
            cycles[row["id"]] = period
    return cycles


def paired(short, long, expected_ids):
    if [r["id"] for r in short] != expected_ids or [r["id"] for r in long] != expected_ids:
        raise ValueError("Prompt IDs or order differ")
    rows = {}
    for a, b in zip(short, long, strict=True):
        early, later = observed_tokens(a), observed_tokens(b)
        rows[a["id"]] = {
            "short_generated_tokens": len(early),
            "long_generated_tokens": len(later),
            "short_eos": a["eos_terminated"],
            "long_eos": b["eos_terminated"],
            "short_capped": a["truncated"],
            "long_capped": b["truncated"],
            "short_tokens_are_exact_prefix": early == later[:len(early)],
            "long_reply_trigram_repeat_rate": round(ngram_repeat_rate(words_of(b["reply"]), 3), 4),
        }
    return {
        "count": len(rows),
        "short_cap_hits": sum(r["short_capped"] for r in rows.values()),
        "short_eos_count": sum(r["short_eos"] for r in rows.values()),
        "long_cap_hits": sum(r["long_capped"] for r in rows.values()),
        "long_eos_count": sum(r["long_eos"] for r in rows.values()),
        "short_capped_then_long_eos": sum(r["short_capped"] and r["long_eos"] for r in rows.values()),
        "exact_prefixes": sum(r["short_tokens_are_exact_prefix"] for r in rows.values()),
        "long_median_tokens": median(r["long_generated_tokens"] for r in rows.values()),
        "long_mean_repeat_rate": round(mean(r["long_reply_trigram_repeat_rate"] for r in rows.values()), 4),
        "long_max_repeat_rate": max(r["long_reply_trigram_repeat_rate"] for r in rows.values()),
        "by_prompt": rows,
    }


def analyze(previous, followup):
    ids = read_json(SUBSET)["prompt_ids"]
    model_paths = {"base": previous / "decode-gate.json", **{
        f"seed-{s}": previous / "evaluation" / f"seed-{s}-long.json" for s in (42, 43)
    }}
    history = {}
    comparison = {}
    if followup is not None:
        spec = read_json(PROTOCOL)["decode"]
        low, high = spec["primary_cap"], spec["conditional_cap"]
        primary_runs = {name: read_json(followup / f"{name}-{low}.json") for name in model_paths}
        selection = read_json(followup / "followup-selection.json")
        capped = [{row["id"] for row in run["rows"] if row["cap_hit"]} for run in primary_runs.values()]
        expected = [key for key in ids if any(key in hits for hits in capped)]
        if max(map(len, capped)) < spec["trigger_per_model"]:
            expected = []
        if selection != {"trigger": spec["trigger_per_model"], "selected_ids": expected}:
            raise ValueError("Conditional subset does not match the frozen cap rule")
    for name, path in model_paths.items():
        data = read_json(path)
        data = data["base"] if name == "base" else data
        history[name] = paired(data["64"], data["256"], ids)
        if followup is None:
            continue
        primary = primary_runs[name]
        comparison[name] = {"primary": paired(data["256"], primary["rows"], ids),
                            "primary_runtime": {k: primary[k] for k in ("elapsed_s", "memory")},
                            "primary_terminal_cycles": terminal_cycles(primary["rows"])}
        if expected:
            conditional = read_json(followup / f"{name}-{high}.json")
            selected = set(expected)
            comparison[name]["conditional"] = paired(
                [row for row in primary["rows"] if row["id"] in selected], conditional["rows"], expected,
            )
            comparison[name]["conditional_runtime"] = {k: conditional[k] for k in ("elapsed_s", "memory")}
            comparison[name]["conditional_terminal_cycles"] = terminal_cycles(conditional["rows"])
    return {
        "subset_sha256": digest(SUBSET),
        "historical_artifacts_sha256": {name: digest(path) for name, path in model_paths.items()},
        "archived_64_vs_256": history,
        "followup_results": comparison,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--followup", type=Path)
    args = parser.parse_args()
    write_json(args.output, analyze(args.previous, args.followup))
