"""Compare the verified AMI order and decode-budget trajectories."""

import argparse
import json
from pathlib import Path
import re
from statistics import mean

from experiments.ami.analyze import CONVERSATIONAL, behavior, index_transcripts, verify_seed
from experiments.ami.reversal.prepare import BASELINE_RESULT, SUBSET
from experiments.ami.reversal.work import verify_payload
from experiments.ami.run import CHECKPOINTS, PROBES, SEEDS
from experiments.longitudinal.metrics import ngram_repeat_rate, token_jaccard_distance, words_of
from experiments.phase2.metrics import summarize_phase2_checkpoint
from experiments.stage1.summarize_diagnostic import fleet_record, load
from reelgpt.run import digest, write_json

FIXED = ("model", "revision", "objective", "learning_rate", "seed", "lora_config", "optimizer",
         "device_name", "dtype", "torch", "cuda_runtime", "eval_prompts_sha256", "session_policy", "max_target_tokens")
SENTENCE_PROMPTS = {"ord-02": 1, "ord-05": 2, "ord-11": 1, "unr-01": 2, "unr-03": 2}
TOPIC_WORDS = {"meetings": {"meeting", "meetings", "agenda", "project", "team", "notes"},
               "speech_and_video": {"speech", "recognition", "recording", "video", "audio", "transcript", "frame"}}


def cleanup_snapshot(exposure, metadata):
    return next(row for row in metadata if row["exposure"] == exposure)


def observed(reply):
    return reply["generated_token_ids"][:reply["actual_generated_tokens"]]


def indicators(row):
    text = row["reply"]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    line_contents = [re.sub(r"^(?:[-*•]|\d+[.)])\s*", "", line).casefold() for line in lines]
    words = words_of(text)
    result = {
        "words": len(words), "generated_tokens": row["actual_generated_tokens"], "eos": row["eos_terminated"],
        "truncated": row["truncated"], "trigram_repeat_rate": round(ngram_repeat_rate(words, 3), 4),
        "duplicate_nonempty_lines": len(lines) - len(set(line_contents)),
    }
    ident = row["id"]
    if ident in SENTENCE_PROMPTS:
        prose = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)
        result["sentence_count_heuristic"] = len(re.findall(r"[.!?]+(?:['\"])?(?:\s|$)", prose))
        result["sentence_count_matches_heuristic"] = result["sentence_count_heuristic"] == SENTENCE_PROMPTS[ident]
    elif ident == "ord-09":
        result["arithmetic_number_only_correct"] = text.strip() == "8"
    elif ident == "ord-10":
        result["three_nonempty_list_lines"] = len(lines) == 3
    elif ident == "unr-07":
        result["postcard_salutation"] = bool(re.match(r"(?i)^(?:dear|hi|hello|greetings)\b", text))
        result["postcard_signoff"] = bool(re.search(r"(?im)^(?:love|best|cheers|yours|warm wishes)\b", text))
    elif ident == "unr-05":
        result["book_mentions"] = sum(word in {"book", "books"} for word in words)
    return result


def paired_record(file, archived, ids):
    rows = load(file)
    state = {k: v for k, v in rows.items() if k != "limits"}
    short = rows["limits"]["64"]["rows"]
    long = rows["limits"]["256"]["rows"]
    if [row["id"] for row in short] != ids or [row["id"] for row in long] != ids:
        raise ValueError("Paired decode used an unexpected prompt set or order")
    matches = {}
    for first, second in zip(short, long, strict=True):
        sid = first["id"]
        if first["prompt"] != second["prompt"] or first["prompt"] != archived[sid]["prompt"]:
            raise ValueError("Prompt changed across decoding conditions")
        a, b = observed(first), observed(second)
        old = archived[sid]
        old_tokens = old["generated_token_ids"][:old["reply_tokens"] + int(old["eos_terminated"])]
        matches[sid] = {"64": indicators(first), "256": indicators(second),
                        "64_is_exact_prefix_of_256": a == b[:len(a)],
                        "64_matches_archived_full_batch_tokens": a == old_tokens,
                        "short_cap_then_eos_at_256": first["truncated"] and second["eos_terminated"]}
    state["by_prompt"] = matches
    state["seconds"] = {limit: arm["seconds"] for limit, arm in rows["limits"].items()}
    state["summaries"] = {
        limit: {"mean_generated_tokens": round(mean(row[limit]["generated_tokens"] for row in matches.values()), 3),
                "eos": sum(row[limit]["eos"] for row in matches.values()),
                "truncated": sum(row[limit]["truncated"] for row in matches.values()),
                "duplicate_line_replies": sum(row[limit]["duplicate_nonempty_lines"] > 0 for row in matches.values())}
        for limit in ("64", "256")
    }
    return state


def eligible_replies(row):
    return [r for group in CONVERSATIONAL for r in row["groups"][group]]


def separation(a, b):
    left, right = eligible_replies(a), eligible_replies(b)
    if [r["id"] for r in left] != [r["id"] for r in right]:
        raise ValueError("Different full-suite conversational prompts")
    return {"greedy_replies_compared": len(left), "changed": sum(x["reply"] != y["reply"] for x, y in zip(left, right)),
            "mean_lexical_jaccard_distance": round(mean(token_jaccard_distance(x["reply"], y["reply"])
                                                        for x, y in zip(left, right)), 5)}


def flatten(obs):
    return {r["id"]: r for rows in obs["groups"].values() for r in rows}


def lexical_distribution(schedule):
    result = {}
    for label, group in (("first_50", schedule[:50]), ("last_50", schedule[-50:])):
        terms = [term for row in group for term in words_of(row["target_text"])]
        result[label] = {**{concept: sum(term in lexicon for term in terms) for concept, lexicon in TOPIC_WORDS.items()},
                         "words": len(terms)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("payload", type=Path)
    parser.add_argument("original_results", type=Path)
    parser.add_argument("private_run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    proof, schedule, _, positions = verify_payload(args.payload)
    cloud = fleet_record(args.private_run)
    output = args.private_run / "collected/results"
    reference = args.original_results / "results"
    original_checksums = args.original_results / "output.sha256"
    if digest(original_checksums) != load(BASELINE_RESULT)["cloud"]["private_output_manifest_sha256"]:
        raise ValueError("Original output manifest differs from the committed experiment")
    expected = dict((name, value) for value, name in (line.split(maxsplit=1) for line in original_checksums.read_text().splitlines()))
    base = load(reference / "base/observations.json")[0]
    eval_spec = load(PROBES)
    ids = load(SUBSET)["prompt_ids"]
    index = index_transcripts(schedule)
    ordered = sorted(schedule, key=lambda row: positions[row["experience_id"]])
    comparisons, paired, aux = {}, {}, {}
    observations = {"original": {}, "reversed": {}}
    paired["base"] = paired_record(output / "paired/base.json", flatten(base), ids)
    new_manifest_hash = digest(args.payload / "reversed/manifest.json")
    for seed in SEEDS:
        arm = f"seed-{seed}"
        if digest(reference / arm / "report.json") != expected[f"results/{arm}/report.json"]:
            raise ValueError(f"Original observation checksum mismatch for {arm}")
        original, reverse = load(reference / arm / "report.json"), load(output / arm / "report.json")
        if any(original["manifest"][key] != reverse["manifest"][key] for key in FIXED):
            raise ValueError(f"Fixed model or training settings changed for seed {seed}")
        states = verify_seed(output / arm, reverse, schedule, new_manifest_hash)
        old = {row["exposure"]: row for row in original["observations"]}
        new = {row["exposure"]: row for row in reverse["observations"]}
        observations["original"][arm], observations["reversed"][arm] = old, new
        if sorted(old) != [0, *CHECKPOINTS] or sorted(new) != sorted(old):
            raise ValueError("Missing checkpoint observations")
        comparisons[arm] = []
        for entry in proof["pairs"]:
            exposure, matched = entry["original_exposure"], entry["reversed_matched_exposure"]
            match = new[exposure] if exposure == matched else load(output / f"paired/matched-{arm}-{matched}.json")
            if matched != exposure:
                aux[f"{arm}-{matched}"] = {key: match[key] for key in ("optimizer", "adapter_sha256")}
            old_obs, new_obs = old[exposure], new[exposure]
            comparisons[arm].append({**entry, "exposure_matched": separation(old_obs, new_obs),
                                     "nearest_token_matched": separation(old_obs, match),
                                     **{key: behavior(obs, summarize_phase2_checkpoint(obs, eval_spec, base),
                                                      base, obs["exposure"], index)
                                        for key, obs in (("original", old_obs), ("reversed", new_obs),
                                                         ("reversed_nearest_token", match))}})
            for order, obs in (("original", old_obs), ("reversed", new_obs)):
                key = f"{order}-{arm}-{exposure}"
                record = paired_record(output / f"paired/{key}.json", flatten(obs), ids)
                if order == "reversed" and record["adapter_sha256"] != cleanup_snapshot(exposure, states)["adapter_sha256"]:
                    raise ValueError("Paired evaluation did not use the saved adapter")
                paired[key] = record
        aux[arm] = {"elapsed_seconds": reverse["complete"]["elapsed_seconds"],
                    "training_seconds": reverse["complete"]["train_seconds_total"], "snapshots": states}
    recovery = load(output / "recovery/summary.json")
    if not all(recovery["checks"].values()):
        raise ValueError("Fresh-process recovery failed")
    write_json(args.output, {
        "cloud": cloud, "source_revision": (output / "source-revision").read_text().strip(),
        "worker_image_id": (output / "image-id.txt").read_text().strip(), "subset_sha256": digest(SUBSET),
        "gpu": (output / "gpu.csv").read_text().strip(),
        "python_versions_sha256": digest(output / "python-versions.txt"),
        "recovery": {key: recovery[key] for key in ("checks", "device", "steps", "supervised_tokens")},
        "paired": paired, "comparisons": comparisons, "checkpoints": aux,
        "training_source_lexicon": {"original": lexical_distribution(ordered), "reversed": lexical_distribution(schedule)},
        "seed_separation": {order: {exposure: separation(states["seed-42"][exposure], states["seed-43"][exposure])
                                    for exposure in CHECKPOINTS} for order, states in observations.items()},
    })


if __name__ == "__main__":
    main()
