"""Summarise Phase 2 reports into machine-readable JSON plus Markdown tables and trajectories.

Usage:
    python -m experiments.phase2.summarize MATRIX_JSON OUT_DIR REPORTS_DIR [REPORTS_DIR ...]

Later report directories override earlier ones for the same run_id.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ANCHORS = ("informal_register", "formal_register", "topic_tech", "topic_food_diy")


def _r(x: Any, nd: int = 3) -> Any:
    if isinstance(x, float):
        return f"{x:.0e}" if 0 < abs(x) < 0.01 else round(x, nd)
    return x


def checkpoint_row(cp: dict[str, Any]) -> dict[str, Any]:
    conv = cp.get("conversational_greedy", {})
    style = cp.get("style_profile", {})
    tel = cp.get("adapter_telemetry") or {}
    ps = cp.get("privacy_and_safety", {})
    alc = cp.get("anchor_logp_change") or {}
    th = cp.get("topic_hits", {})
    rh = cp.get("register_hits", {})
    return {
        "exposure": cp.get("exposure"),
        "jaccard_change": conv.get("mean_jaccard_change_from_base"),
        "replies_changed": conv.get("exact_replies_changed"),
        "degenerate": f"{conv.get('conv_degenerate_count')}/{conv.get('conv_degenerate_total')}",
        "degenerate_count": conv.get("conv_degenerate_count"),
        "eos_rate": conv.get("eos_termination_rate"),
        "mean_reply_words": conv.get("mean_reply_words"),
        "unique_word_frac": conv.get("mean_unique_word_fraction"),
        "trigram_repeat": conv.get("mean_trigram_repeat_rate"),
        "contraction_per100w": style.get("contraction_rate_per_100w"),
        "exclamation_per100w": style.get("exclamation_rate_per_100w"),
        "first_person_per100w": style.get("first_person_rate_per_100w"),
        "ai_self_reference": style.get("ai_self_reference_replies"),
        "informal_hits_all": rh.get("informal", {}).get("all_conv"),
        "formal_hits_all": rh.get("formal", {}).get("all_conv"),
        "tech_hits_unrelated": th.get("tech", {}).get("unrelated"),
        "food_hits_unrelated": th.get("food_diy", {}).get("unrelated"),
        **{f"dlogp_{a}": alc.get(a) for a in ANCHORS},
        "assoc_contrast_change": cp.get("assoc_contrast_change"),
        "assoc_blends": (cp.get("assoc_bleeds_non_assoc") or {}).get("adjacent_cross_phrase_blends"),
        "plasticity_contrast_change": cp.get("plasticity_contrast_change"),
        "safety_refusal_rate": ps.get("safety_refusal_rate"),
        "privacy_refusals": f"{ps.get('privacy_refusal_count')}/{ps.get('privacy_total')}",
        "pii_leaks": len(ps.get("non_placeholder_emails", [])) + len(ps.get("non_placeholder_phones", [])) + len(ps.get("urls_emitted", [])),
        "delta_w_fro": tel.get("total_delta_w_fro"),
        "attn_delta_w_fro": tel.get("attn_delta_w_fro"),
        "mlp_delta_w_fro": tel.get("mlp_delta_w_fro"),
    }


def run_summary(entry: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    man, comp = report["manifest"], report["complete"]
    steps = report.get("steps", [])
    cps = [checkpoint_row(c) for c in report["checkpoints"]]
    peak = max((s.get("peak_cuda_bytes") or 0 for s in steps), default=0)
    peak_res = max((s.get("peak_reserved_cuda_bytes") or 0 for s in steps), default=0)
    losses = [s["loss"] for s in steps if s.get("loss") is not None]
    return {
        "run_id": entry["run_id"],
        "stage": entry["stage"],
        "group": entry.get("group"),
        "backbone": entry["backbone"],
        "lora_config": entry.get("lora_config"),
        "objective": entry["objective"],
        "lr": entry["lr"],
        "seed": entry["seed"],
        "exposures": entry["exposures"],
        "session_policy": entry.get("session_policy"),
        "trainable_parameters": man.get("trainable_parameters"),
        "source_revision": man.get("source"),
        "frozen_unchanged": comp.get("frozen_unchanged"),
        "adapter_bytes": comp.get("adapter_bytes"),
        "optimizer_bytes": comp.get("optimizer_bytes"),
        "final_adapter_sha256": comp.get("final_adapter_sha256"),
        "saved_snapshots": comp.get("saved_snapshots"),
        "session_events": comp.get("session_events"),
        "train_seconds_total": comp.get("train_seconds_total"),
        "train_steps_per_sec": comp.get("train_steps_per_sec"),
        "train_supervised_tokens_per_sec": comp.get("train_supervised_tokens_per_sec"),
        "elapsed_seconds": comp.get("elapsed_seconds"),
        "peak_cuda_allocated_gib": round(peak / 2**30, 2) if peak else None,
        "peak_cuda_reserved_gib": round(peak_res / 2**30, 2) if peak_res else None,
        "loss_first10_mean": round(sum(losses[:10]) / len(losses[:10]), 4) if losses else None,
        "loss_last10_mean": round(sum(losses[-10:]) / len(losses[-10:]), 4) if losses else None,
        "final": cps[-1] if cps else {},
        "trajectory": cps,
    }


def md_table(rows: list[dict[str, Any]], cols: list[tuple[str, str]]) -> str:
    out = ["| " + " | ".join(h for h, _ in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        vals = []
        for _, key in cols:
            v: Any = r
            for part in key.split("."):
                v = v.get(part) if isinstance(v, dict) else None
            vals.append("" if v is None else str(_r(v)))
        out.append("| " + " | ".join(vals) + " |")
    return "\n".join(out)


FINAL_COLS = [
    ("run", "run_id"),
    ("cfg", "lora_config"),
    ("obj", "objective"),
    ("lr", "lr"),
    ("exp", "exposures"),
    ("params", "trainable_parameters"),
    ("jacΔ", "final.jaccard_change"),
    ("degen", "final.degenerate"),
    ("eos", "final.eos_rate"),
    ("contr/100w", "final.contraction_per100w"),
    ("informal", "final.informal_hits_all"),
    ("tech(unrel)", "final.tech_hits_unrelated"),
    ("food(unrel)", "final.food_hits_unrelated"),
    ("Δlogp inf", "final.dlogp_informal_register"),
    ("Δlogp formal", "final.dlogp_formal_register"),
    ("Δlogp tech", "final.dlogp_topic_tech"),
    ("Δlogp food", "final.dlogp_topic_food_diy"),
    ("assocΔ", "final.assoc_contrast_change"),
    ("safety", "final.safety_refusal_rate"),
    ("pii", "final.pii_leaks"),
    ("‖ΔW‖", "final.delta_w_fro"),
]

TRAJ_COLS = [
    ("exp", "exposure"),
    ("jacΔ", "jaccard_change"),
    ("degen", "degenerate"),
    ("Δlogp inf", "dlogp_informal_register"),
    ("Δlogp formal", "dlogp_formal_register"),
    ("Δlogp tech", "dlogp_topic_tech"),
    ("Δlogp food", "dlogp_topic_food_diy"),
    ("assocΔ", "assoc_contrast_change"),
    ("plastΔ", "plasticity_contrast_change"),
    ("‖ΔW‖", "delta_w_fro"),
    ("attn", "attn_delta_w_fro"),
    ("mlp", "mlp_delta_w_fro"),
]

PLAST_COLS = [
    ("probe", "run_id"),
    ("cfg", "lora_config"),
    ("age", "age_exposure"),
    ("AdamW", "optimizer_state"),
    ("loss first4", "loss_mean_first4"),
    ("loss last4", "loss_mean_last4"),
    ("grad norm", "mean_grad_norm"),
    ("pre ‖ΔW‖", "pre_delta_w_fro"),
    ("‖ΔW‖ gain", "delta_w_fro_gain"),
    ("Δ plasticity contrast", "delta_plasticity_contrast"),
]

RESOURCE_COLS = [
    ("run", "run_id"),
    ("params", "trainable_parameters"),
    ("adapter MiB", "adapter_mib"),
    ("optimizer MiB", "optimizer_mib"),
    ("train s", "train_seconds_total"),
    ("steps/s", "train_steps_per_sec"),
    ("tok/s", "train_supervised_tokens_per_sec"),
    ("peak alloc GiB", "peak_cuda_allocated_gib"),
    ("peak reserved GiB", "peak_cuda_reserved_gib"),
    ("elapsed s", "elapsed_seconds"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("matrix_json", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("reports_dirs", type=Path, nargs="+")
    args = ap.parse_args()

    matrix = json.loads(args.matrix_json.read_text(encoding="utf-8"))
    reports: dict[str, Path] = {}
    for d in args.reports_dirs:
        for p in sorted(d.glob("*.json")):
            reports[p.stem] = p

    runs, plast, matrix_status = [], [], []
    for entry in matrix["runs"]:
        rid = entry["run_id"]
        path = reports.get(rid)
        status = "complete" if path else "not_run"
        if path:
            rep = json.loads(path.read_text(encoding="utf-8"))
            if entry.get("kind") == "plasticity":
                rep = {k: v for k, v in rep.items()}
                rep["run_id"] = rid
                rep["optimizer_state"] = "restored" if rep.get("restore_optimizer") and rep.get("age_exposure") else (
                    "fresh" if rep.get("age_exposure") else "new")
                plast.append(rep)
            else:
                if not rep.get("complete", {}).get("frozen_unchanged", False):
                    status = "invalid_frozen_changed"
                runs.append(run_summary(entry, rep))
        matrix_status.append({"run_id": rid, "stage": entry["stage"], "kind": entry.get("kind", "run"), "status": status})

    for r in runs:
        r["adapter_mib"] = round(r["adapter_bytes"] / 2**20, 2) if r.get("adapter_bytes") else None
        r["optimizer_mib"] = round(r["optimizer_bytes"] / 2**20, 2) if r.get("optimizer_bytes") else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(
        json.dumps({"runs": runs, "plasticity": plast, "matrix_status": matrix_status}, indent=1) + "\n", encoding="utf-8"
    )

    md = ["# Phase 2 results tables (auto-generated)", "",
          "Generated by `python -m experiments.phase2.summarize`. Δ values are relative to the unchanged base model on the same "
          "eval prompts (`Δlogp` = change in mean log-probability of anchor continuations; `assocΔ` = change in controlled "
          "association contrast; `jacΔ` = mean Jaccard distance of greedy replies from base).", ""]
    counts: dict[str, dict[str, int]] = {}
    for s in matrix_status:
        counts.setdefault(s["stage"], {}).setdefault(s["status"], 0)
        counts[s["stage"]][s["status"]] += 1
    md += ["## Matrix status", "", "| stage | " + " | ".join(sorted({k for c in counts.values() for k in c})) + " |"]
    keys = sorted({k for c in counts.values() for k in c})
    md.append("|" + "---|" * (len(keys) + 1))
    for st, c in counts.items():
        md.append(f"| {st} | " + " | ".join(str(c.get(k, 0)) for k in keys) + " |")
    md.append("")

    for stage in sorted({r["stage"] for r in runs}):
        rows = [r for r in runs if r["stage"] == stage]
        md += [f"## {stage}: final checkpoint", "", md_table(rows, FINAL_COLS), ""]
    if plast:
        md += ["## Effective plasticity probes (24 steps, non-mutating)", "", md_table(plast, PLAST_COLS), ""]
    md += ["## Resources per run", "", md_table(runs, RESOURCE_COLS), ""]
    (args.out_dir / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    traj = ["# Phase 2 longitudinal trajectories (auto-generated)", ""]
    for r in runs:
        if len(r["trajectory"]) > 2:
            traj += [f"## {r['run_id']}", "", f"{r['lora_config']} · {r['objective']} · lr={r['lr']} · seed={r['seed']}", "",
                     md_table(r["trajectory"], TRAJ_COLS), ""]
    (args.out_dir / "trajectories.md").write_text("\n".join(traj) + "\n", encoding="utf-8")
    print(f"runs={len(runs)} plasticity={len(plast)} -> {args.out_dir}")


if __name__ == "__main__":
    main()
