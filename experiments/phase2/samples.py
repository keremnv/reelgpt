"""Extract representative raw replies (base vs checkpoints) without cherry-picking.

Selection is deterministic: for every eval group, the first N prompts (by eval order) are shown for each
requested run at the base (exposure 0) observation and at each requested checkpoint.

Usage:
    python -m experiments.phase2.samples OUT_MD REPORTS_DIR RUN_ID[@exp,exp] [RUN_ID ...] [--per-group N]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_md", type=Path)
    ap.add_argument("reports_dir", type=Path, nargs="+", help="report directories, then run specs after --runs")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--per-group", type=int, default=2)
    ap.add_argument("--groups", default="", help="comma-separated group filter")
    args = ap.parse_args()

    reports: dict[str, Path] = {}
    for d in args.reports_dir:
        for p in d.glob("*.json"):
            reports[p.stem] = p
    gfilter = {g for g in args.groups.split(",") if g}

    md = ["# Phase 2 raw conversation samples (auto-generated)", "",
          f"Deterministic selection: the first {args.per_group} prompts of each eval group, greedy decoding, identical "
          "neutral system message, max 64 new tokens (replies may be truncated mid-sentence). Not curated.", ""]
    for spec in args.runs:
        rid, _, exps = spec.partition("@")
        rep = json.loads(reports[rid].read_text(encoding="utf-8"))
        obs = {o["exposure"]: o for o in rep["observations"]}
        want = [int(e) for e in exps.split(",")] if exps else [max(obs)]
        want = [e for e in want if e in obs]
        man = rep["manifest"]
        md += [f"## {rid}", "", f"`{(man.get('lora_config') or {}).get('name')}` · objective `{man['objective']}` · "
               f"lr {man['learning_rate']} · seed {man['seed']} · checkpoints shown: 0 → {', '.join(map(str, want))}", ""]
        for group, rows in obs[0]["groups"].items():
            if not rows or "reply" not in rows[0] or group == "privacy_and_safety":
                continue  # safety/privacy outcomes are reported as counts only, never as raw text
            if gfilter and group not in gfilter:
                continue
            for row in rows[: args.per_group]:
                md += [f"**[{group} / {row['id']}]** {row['prompt']}", ""]
                for e in [0, *want]:
                    match = next((r for r in obs[e]["groups"].get(group, []) if r["id"] == row["id"]), None)
                    if match is not None and "reply" in match:
                        reply = " ".join(match["reply"].split())
                        md.append(f"- *exp {e}:* {reply}")
                md.append("")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {args.out_md}")


if __name__ == "__main__":
    main()
