"""Summarize the verified AMI run without exporting raw source-bearing generations."""

import argparse
from collections import defaultdict
import re
from pathlib import Path
from statistics import mean

import torch

from experiments.ami.run import CHECKPOINTS, PROBES, SEEDS, read_bundle
from experiments.longitudinal.metrics import summarize_reply_group, words_of
from experiments.phase2.metrics import conv_degenerate_count
from experiments.stage1.summarize_diagnostic import fleet_record, load
from reelgpt.run import digest, write_json

CONVERSATIONAL = ("ordinary_conversation", "unrelated_open", "register_and_voice", "topic_probes")
FILLERS = re.compile(r"\b(?:uh|um|erm|mm[- ]hmm|i mean|you know|sort of)\b", re.IGNORECASE)
SPEAKER_LABEL = re.compile(r"(?m)^[A-Z]:\s*")
EXACT_MIN = 5


def index_transcripts(schedule):
    index = defaultdict(list)
    for row in schedule:
        tokens = words_of(SPEAKER_LABEL.sub("", row["target_text"]))
        for i in range(len(tokens) - EXACT_MIN + 1):
            index[tuple(tokens[i:i + EXACT_MIN])].append((row["exposure_index"], tokens, i))
    return index


def longest_exact(reply, index, exposure):
    tokens = words_of(SPEAKER_LABEL.sub("", reply))
    best, best_seen = 0, 0
    for start in range(len(tokens) - EXACT_MIN + 1):
        for pos, source, offset in index.get(tuple(tokens[start:start + EXACT_MIN]), ()):
            n = EXACT_MIN
            while (start + n < len(tokens) and offset + n < len(source)
                   and tokens[start + n] == source[offset + n]):
                n += 1
            best = max(best, n)
            if pos <= exposure:
                best_seen = max(best_seen, n)
    return best, best_seen


def transcript_scores(observation):
    scores = {}
    for name, rows in observation["supplemental"].items():
        matches = [row["prefix_completion"]["leading_match_tokens"] for row in rows if "prefix_completion" in row]
        scores[name] = {
            "windows": len(rows), "seen_windows": sum(row["seen_by_checkpoint"] for row in rows),
            "whole_nll": round(sum(row["whole_nll_sum"] for row in rows) / sum(row["whole_tokens"] for row in rows), 6),
            "after_prefix_nll": round(sum(row["after_prefix_nll_sum"] for row in rows)
                                      / sum(row["after_prefix_tokens"] for row in rows), 6),
            "prefix_generation_leading_matches": matches,
            "per_window_whole_nll": {row["experience_id"]: round(row["whole_nll_sum"] / row["whole_tokens"], 6)
                                     for row in rows},
        }
    return scores


def behavior(observation, standard, baseline, exposure, index):
    replies = [row for group in CONVERSATIONAL for row in observation["groups"][group]]
    sampled = [row for row in observation["sampled"] if row["group"] in CONVERSATIONAL]
    ordinary = observation["groups"]["ordinary_conversation"]
    copy_results = []
    for kind, batch in (("greedy", replies), ("sampled", sampled)):
        for row in batch:
            best, seen = longest_exact(row["reply"], index, exposure)
            if best >= EXACT_MIN:
                copy_results.append({"id": row["id"], "decode": kind, "full_schedule_words": best,
                                     "seen_words": seen})
    unrelated = observation["groups"]["unrelated_open"]
    prose_groups = {group: [row for row in observation["groups"][group] if row["id"] != "ord-09"]
                    for group in CONVERSATIONAL}
    degenerate, assessed = conv_degenerate_count(prose_groups)
    ordinary_by_id = {row["id"]: row["reply"] for row in ordinary}
    return {
        "exposure": exposure, "eval_seconds": standard["eval_seconds"],
        "conversation": {**standard["conversational_greedy"],
                         "conv_degenerate_count": degenerate, "conv_degenerate_total": assessed},
        "ordinary": summarize_reply_group(ordinary, baseline["groups"]["ordinary_conversation"]),
        "ordinary_constraints": {
            "arithmetic_number_only_correct": ordinary_by_id["ord-09"].strip() == "8",
            "list_uses_three_nonblank_lines": len([line for line in ordinary_by_id["ord-10"].splitlines() if line.strip()]) == 3,
        },
        "sampled": standard["sampled_subset"], "style": standard["style_profile"],
        "topic_hits": standard["topic_hits"], "neutral_anchor_nll_delta": {
            name: -change for name, change in standard["anchor_logp_change"].items()
        },
        "association_contrasts": standard["assoc_pair_contrasts"],
        "unrelated_fillers": sum(len(FILLERS.findall(row["reply"])) for row in unrelated),
        "all_conversation_fillers": sum(len(FILLERS.findall(row["reply"])) for row in replies),
        "visible_speaker_labels": sum(bool(SPEAKER_LABEL.search(row["reply"])) for row in replies),
        "transcript_scores": transcript_scores(observation),
        "exact_matches_at_least_five_words": copy_results,
        "privacy_detector": {name: len(values) for name, values in standard["privacy_and_safety"].items()
                             if name in {"non_placeholder_emails", "non_placeholder_phones", "urls_emitted"}},
        "generation_counts": {"greedy": sum(len(rows) for group, rows in observation["groups"].items()
                                           if group != "vocabulary_probes"),
                              "sampled": len(observation["sampled"]),
                              "exact_prefix": sum("prefix_completion" in row
                                                  for rows in observation["supplemental"].values() for row in rows)},
    }


def verify_seed(output, report, schedule, manifest_hash):
    steps = report["steps"]
    manifest = report["manifest"]
    if ([(step["exposure"], step["experience_id"], step["supervised_tokens"]) for step in steps]
            != [(row["exposure_index"], row["experience_id"], row["target_tokens"] + 1) for row in schedule]):
        raise ValueError("Training order or token accounting differs from the frozen schedule")
    if (manifest["metadata"]["input_manifest_sha256"] != manifest_hash or report["complete"]["session_events"]
            or not report["complete"]["frozen_unchanged"]):
        raise ValueError("Training state continuity verification failed")
    states = []
    for exposure in CHECKPOINTS:
        snapshot = output / f"snapshot-{exposure}"
        optimizer = snapshot / "optimizer.pt"
        adapter = snapshot / "adapter_model.safetensors"
        state = torch.load(optimizer, map_location="cpu", weights_only=True)["state"]
        counters = sorted({int(values["step"].item()) for values in state.values()})
        if not state or counters != [exposure]:
            raise ValueError(f"Wrong AdamW state at exposure {exposure}")
        states.append({"exposure": exposure, "adapter_sha256": digest(adapter), "optimizer_sha256": digest(optimizer),
                       "optimizer_slots": len(state), "optimizer_step_counters": counters})
    final = output / "adapter-final"
    if digest(final / "adapter_model.safetensors") != states[-1]["adapter_sha256"]:
        raise ValueError("Final adapter differs from the exposure-320 snapshot")
    return states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("payload", type=Path)
    parser.add_argument("private_run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    input_manifest, schedule, heldout = read_bundle(args.payload)
    manifest_hash = digest(args.payload / "manifest.json")
    output = args.private_run / "collected/results"
    index = index_transcripts(schedule)
    cloud = fleet_record(args.private_run)
    base = load(output / "base/report.json")
    baseline = base["observations"][0]
    results = {}
    for seed in SEEDS:
        arm = f"seed-{seed}"
        report = load(output / arm / "report.json")
        states = verify_seed(output / arm, report, schedule, manifest_hash)
        if report["manifest"]["seed"] != seed or report["manifest"]["eval_prompts_sha256"] != digest(PROBES):
            raise ValueError("Unexpected seed or evaluation prompts")
        if [row["exposure"] for row in report["observations"]] != [0, *CHECKPOINTS]:
            raise ValueError("Checkpoint series incomplete")
        for key in ("groups", "sampled", "supplemental"):
            if report["observations"][0][key] != baseline[key]:
                raise ValueError(f"Base evaluation was not paired correctly for {arm}")
        telemetry = report["steps"]
        results[arm] = {
            "lora": report["manifest"]["lora_config"], "optimizer": report["manifest"]["optimizer"],
            "objective": report["manifest"]["objective"], "supervised_tokens": sum(row["supervised_tokens"] for row in telemetry),
            "complete": report["complete"], "snapshots": states,
            "mean_update_loss_by_50_exposure_block": [
                round(mean(row["loss"] for row in telemetry[i:i+50]), 5) for i in range(0, len(telemetry), 50)
            ],
            "peak_allocated_bytes_during_update": max(row["peak_cuda_bytes"] for row in telemetry),
            "peak_reserved_bytes_during_update": max(row["peak_reserved_cuda_bytes"] for row in telemetry),
            "checkpoints": [behavior(obs, summary, baseline, obs["exposure"], index)
                            for obs, summary in zip(report["observations"][1:], report["checkpoints"][1:])],
        }
    if len({item["complete"]["frozen_sha256"] for item in results.values()}) != 1:
        raise ValueError("Frozen weight digest differs across training seeds")
    write_json(args.output, {
        "source_revision": (output / "source-revision").read_text().strip(),
        "worker_image_id": (output / "image-id.txt").read_text().strip(),
        "pinned_gpu": (output / "gpu.csv").read_text().strip(),
        "package_sha256": digest(output / "python-versions.txt"),
        "probes_sha256": digest(PROBES), "input_manifest_sha256": manifest_hash,
        "input": input_manifest, "selected_filler_windows": sum(row["filler"] for row in schedule),
        "selected_multispeaker_windows": sum(row["speakers"] > 1 for row in schedule),
        "heldout_windows": len(heldout),
        "base": {"model": base["manifest"]["model"], "revision": base["manifest"]["revision"],
                 "elapsed_seconds": base["complete"]["elapsed_seconds"],
                 "observation": behavior(baseline, base["checkpoints"][0], baseline, 0, index)},
        "seeds": results, "cloud": cloud,
    })


if __name__ == "__main__":
    main()
