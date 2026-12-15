"""Post-hoc checks for reply length and individual sessions in B.3."""

import re
from datetime import datetime
from pathlib import Path

from experiments.open_video.stage_a2_analyze import FOOD_LEXICON, SCITECH_LEXICON
from experiments.gemma.validate import read_json
from reelgpt.run import write_json


def session_counts(doc):
    counts = {}
    for session in doc["greedy_sessions"]:
        if session.get("prompted_association_only"):
            continue
        words = re.findall("[a-z]+", " ".join(t["reply"] for t in session["turns"]).lower())
        balance = sum((w in FOOD_LEXICON) - (w in SCITECH_LEXICON) for w in words)
        counts[session["id"]] = (balance, len(words))
    if len(counts) != 11:
        raise ValueError("Expected 11 unprompted sessions")
    return counts


def contrast(food, sci):
    if food.keys() != sci.keys():
        raise ValueError("Unmatched sessions")
    contributions = {k: food[k][0] - sci[k][0] for k in food}
    total = sum(contributions.values())
    omitted = [total - c for c in contributions.values()]

    def rate(group):
        return 1000 * sum(x for x, _ in group.values()) / sum(n for _, n in group.values())

    return dict(raw=total, per_1000_words=round(rate(food) - rate(sci), 3),
                omit_one_min=min(omitted), omit_one_max=max(omitted), contributions=contributions)


def main():
    root = Path(".local/open-video")
    out = Path("results/open-video/stage-b3")
    receipt = read_json(out / "execution-receipt.json")
    summary = read_json(out / "summary.json")
    groups = {}
    seconds = 0
    for entry in receipt["workers"]:
        matches = [p.parent for p in root.glob("stage-b3-run-*/instance")
                   if p.read_text().strip() == entry["instance_id"]]
        worker, = matches
        end = datetime.fromisoformat((worker / "termination-verified.txt").read_text().strip())
        seconds += (end - datetime.fromisoformat(entry["launch_time_utc"])).total_seconds()
        for sid in summary["worker_completed"][entry["worker_label"]]["new_1t_states_completed"]:
            doc = read_json(worker / "collected/results/evaluation" / f"{sid}-multiturn.json")
            groups[sid] = session_counts(doc)
    checks = {}
    for arm in ("b5m", "b5u"):
        for step in (32, 64):
            pair = {str(seed): contrast(*(groups[f"{t}-{arm}-s{seed}-step-{step}"]
                                          for t in ("food", "scitech"))) for seed in (42, 43)}
            pooled = sum(item["raw"] for item in pair.values()) / 2
            expected = summary["double_dissociation"][arm.capitalize()][f"step_{step}"]
            if pooled != expected["mt_lex_ddi_food_gain_plus_sci_gain"]:
                raise ValueError("Recount disagrees with primary summary")
            checks[f"{arm}-{step}"] = pair
    rate = receipt["list_rate_breakdown_usd_per_hr"][receipt["instance_type"]]
    write_json(out / "sensitivity.json", dict(
        unprompted_greedy_multiturn=checks, launch_to_termination_verified_seconds=seconds,
        completed_compute_estimate_usd=round(seconds * rate / 3600, 4),
    ))


if __name__ == "__main__":
    main()
