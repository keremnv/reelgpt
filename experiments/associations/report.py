"""Summarize a run while preserving its raw data beside the report."""

import argparse
import json
import re
from pathlib import Path
from statistics import mean

from reelgpt.run import write_json

HERE = Path(__file__).resolve().parent


def contrast(rows):
    by_event = [
        mean(row["phrase_mean_logp"][0] - row["phrase_mean_logp"][1]
             for row in rows if row["event"] == event)
        for event in (0, 1)
    ]
    return (by_event[0] - by_event[1]) / 2


def scores(record, phrases):
    related = record["association"]
    unrelated = record["unrelated"]
    general = record["general"]
    neutral = list(zip(*(row["phrase_mean_logp"] for row in record["vocabulary"])))
    words = [re.findall(r"\w+", row["reply"].casefold()) for row in general]
    spontaneous = [sum(bool(re.search(r"\b" + re.escape(phrase) + r"\b", row["reply"].casefold()))
                       for row in unrelated) for phrase in phrases]
    video = record["video_heldout"]
    return {
        "association_contrast": contrast(related),
        "neutral_mean_logp": [mean(column) for column in neutral],
        "unrelated_exact_mentions": spontaneous,
        "unrelated_prompt_count": len(unrelated),
        "general_mean_reply_words": mean(map(len, words)),
        "general_mean_unique_word_fraction": mean(len(set(row)) / max(1, len(row)) for row in words),
        "general_replies": [row["reply"] for row in general],
        "video_contrast": ((video[0][0] - video[0][1]) - (video[1][0] - video[1][1])) / 2 if video else None,
        "text_evaluation_seconds": record["seconds"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true", help="Report saved checkpoints of an interrupted run")
    args = parser.parse_args()
    design = json.loads((HERE / "design.json").read_text())
    paths = ("manifest", "steps", "observations")
    objects = {name: json.loads((args.run / f"{name}.json").read_text()) for name in paths}
    completion = args.run / "complete.json"
    if not completion.exists() and not args.allow_incomplete:
        parser.error("run is incomplete; use --allow-incomplete to report saved checkpoints")
    objects["complete"] = json.loads(completion.read_text()) if completion.exists() else None
    checkpoints = [{"send": row["send"], **scores(row, design["phrases"])}
                   for row in objects["observations"]]
    base = checkpoints[0]
    for row in checkpoints:
        row["association_change"] = row["association_contrast"] - base["association_contrast"]
        row["neutral_logp_change"] = [v - b for v, b in zip(row["neutral_mean_logp"], base["neutral_mean_logp"])]
        row["general_replies_changed"] = sum(a != b for a, b in zip(row["general_replies"], base["general_replies"]))
        row["video_contrast_change"] = (row["video_contrast"] - base["video_contrast"]
                                        if row["video_contrast"] is not None else None)
    write_json(args.output, {"phrases": design["phrases"], "checkpoints": checkpoints, **objects})


if __name__ == "__main__":
    main()
