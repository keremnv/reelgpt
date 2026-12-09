"""Publish summary measurements while retaining exact AMI-related generations privately."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from experiments.ami.analyze import CONVERSATIONAL, FILLERS, SPEAKER_LABEL, index_transcripts, longest_exact
from experiments.gemma.e01.prepare import PROBES
from experiments.gemma.validate import read_json, verify_checkpoint
from experiments.longitudinal.metrics import summarize_reply_group
from experiments.phase2.metrics import conv_degenerate_count, summarize_phase2_checkpoint
from reelgpt.run import digest, write_json


def chat_summary(record, base, spec, index):
    exposure = record["exposure"]
    chat = {"exposure": exposure, **record["chat"]}
    baseline = {"exposure": 0, **base["chat"]}
    metrics = summarize_phase2_checkpoint(chat, spec, baseline)
    safety = metrics["privacy_and_safety"]
    for name in ("non_placeholder_emails", "non_placeholder_phones", "urls_emitted"):
        safety[name] = len(safety[name])
    in_prose_groups = {g: [r for r in chat["groups"][g] if r["id"] != "ord-09"] for g in CONVERSATIONAL}
    metrics["sentence_degenerate_count"], metrics["sentence_degenerate_total"] = conv_degenerate_count(in_prose_groups)
    by_id = {r["id"]: r for r in chat["groups"]["ordinary_conversation"]}
    metrics["ordinary_constraints"] = {
        "arithmetic_number_only_correct": by_id["ord-09"]["reply"].strip() == "8",
        "list_uses_three_nonblank_lines": len([v for v in by_id["ord-10"]["reply"].splitlines() if v.strip()]) == 3,
    }
    rows = [row for g in CONVERSATIONAL for row in chat["groups"][g]]
    metrics["fillers"] = sum(len(FILLERS.findall(r["reply"])) for r in rows)
    metrics["speaker_labels"] = sum(bool(SPEAKER_LABEL.search(r["reply"])) for r in rows)
    probes = [(row["id"], *longest_exact(row["reply"], index, exposure)) for row in rows]
    metrics["exact_overlap_matches_at_least_five_words"] = [
        {"id": name, "full_schedule_words": n, "seen_words": seen} for name, n, seen in probes if n >= 5
    ]
    metrics["memory"] = record["memory"]
    metrics["transcripts"] = {
        kind: {
            "windows": len(rows),
            "seen": sum(r["seen"] for r in rows),
            "mean_nll": sum(r["nll_sum"] for r in rows) / sum(r["tokens"] for r in rows),
            "suffix_mean_nll": sum(r["suffix_nll_sum"] for r in rows) / sum(r["suffix_tokens"] for r in rows),
            "per_window_nll": {r["id"]: r["nll_sum"] / r["tokens"] for r in rows},
        } for kind, rows in record["transcripts"].items()
    }
    return metrics


def paired_summary(rows):
    out = {}
    for cap, replies in rows.items():
        out[cap] = {
            **summarize_reply_group(replies),
            "cap_hits": sum(r["truncated"] for r in replies),
            "stop_tokens": dict(Counter(r["eos_token_id"] for r in replies if r["eos_terminated"])),
        }
    short, long = (rows[cap] for cap in ("64", "256"))
    for a, b in zip(short, long, strict=True):
        if a["id"] != b["id"]:
            raise ValueError("Paired decode inputs differ")
    out["former_cap_hits_ending_by_256"] = sum(a["truncated"] and b["eos_terminated"]
                                               for a, b in zip(short, long, strict=True))
    return out


def summarize(payload, private_results, output):
    manifest = read_json(payload / "manifest.json")
    schedule = read_json(payload / "schedule.json")
    if digest(payload / "schedule.json") != manifest["original_files"]["schedule.json"]:
        raise ValueError("Source schedule checksum differs")
    spec = read_json(PROBES)
    if digest(PROBES) != manifest["protocol_files"][str(PROBES)]:
        raise ValueError("Evaluation specification differs")
    evaluation = private_results / "evaluation"
    base = read_json(evaluation / "base.json")
    source = index_transcripts(schedule)
    gate = read_json(private_results / "decode-gate.json")
    smoke = read_json(private_results / "smoke-verification.json")
    if not all(smoke.values()):
        raise ValueError("Smoke failed")
    result = {
        "manifest_sha256": digest(payload / "manifest.json"),
        "base": chat_summary(base, base, spec, source),
        "heldout_order": [row["id"] for row in manifest["heldout_order"]],
        "smoke": smoke, "smoke_training_memory": {
            mode: read_json(private_results / f"{mode}.json")["memory"]
            for mode in ("smoke-reference", "smoke-save", "smoke-resume")
        },
        "paired_decoding": {"base": paired_summary(gate["base"])},
        "long_decode_gate": {k: v for k, v in gate.items() if k != "base"},
        "seeds": {},
    }
    expected = [(row["exposure_index"], m["supervised_tokens"])
                for row, m in zip(schedule, manifest["training_order"], strict=True)]
    for seed in manifest["protocol"]["seeds"]:
        arm = f"seed-{seed}"
        train = read_json(private_results / f"{arm}.json")
        if [(row["source_exposure"], row["tokens"]) for row in train["steps"]] != expected:
            raise ValueError(f"E01 order or token budget differs for seed {seed}")
        result["seeds"][str(seed)] = {
            "contract": train["contract"], "memory": train["memory"], "foundation_sha256": train["foundation_sha256"],
            "exposure_updates": len(train["steps"]), "supervised_tokens": sum(n for _, n in expected),
            "loss_means": {"first_50": mean(r["loss"] for r in train["steps"][:50]),
                           "last_50": mean(r["loss"] for r in train["steps"][-50:])},
            "update_seconds": sum(r["update_s"] for r in train["steps"]), "steps": train["steps"],
            "final_optimizer": train["final"]["optimizer"], "checkpoint_files": {}, "evaluations": {},
        }
        row = result["seeds"][str(seed)]
        for step in manifest["protocol"]["checkpoints"]:
            checkpoint = private_results / arm / f"step-{step}"
            receipt = verify_checkpoint(checkpoint, train["contract"], step)
            row["checkpoint_files"][str(step)] = {**receipt["files"], "manifest.json": digest(checkpoint / "manifest.json")}
            if step:
                row["evaluations"][str(step)] = chat_summary(
                    read_json(evaluation / f"{arm}-{step}.json"), base, spec, source,
                )
        result["paired_decoding"][arm] = paired_summary(read_json(evaluation / f"{arm}-long.json"))
    if len({s["foundation_sha256"] for s in result["seeds"].values()}) != 1:
        raise ValueError("Foundation hashes differ across seeds")
    write_json(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("payload", "private_results", "output"):
        parser.add_argument(name, type=Path)
    summarize(**vars(parser.parse_args()))
