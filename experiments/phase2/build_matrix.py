"""Compile the staged Phase 2 experimental matrix (pilots, longitudinal, streams/PeerTube, objectives/associations/plasticity, base-vs-instruct)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiments.longitudinal.controlled_associations import (
    build_controlled_association_schedule,
    build_natural_schedule,
    build_phased_schedule,
    load_jsonl,
)
from experiments.phase2.train_eval import EVAL_PROMPTS_PATH
from reelgpt.run import digest, write_json


def _reformat_peertube_records(records: list[dict[str, Any]], rep_key: str) -> list[dict[str, Any]]:
    """Select one of the three faithful ingestion representations (concat, labelled, temporal)."""
    out = []
    for r in records:
        rec = dict(r)
        reps = rec.get("representations") or {}
        if rep_key in reps and reps[rep_key] is not None:
            rec["training_text"] = reps[rep_key]
        out.append(rec)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--common-pile-root", type=Path, required=True)
    parser.add_argument("--peertube-corpus", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    # Drift-calibrated LRs for Stages B-E (defaults tuned via Stage A pilots if needed)
    parser.add_argument("--lr-final4", type=float, default=3e-4)
    parser.add_argument("--lr-all28-qv", type=float, default=1e-4)
    parser.add_argument("--lr-mlp", type=float, default=1e-4)
    parser.add_argument("--lr-attn13", type=float, default=1e-4)
    parser.add_argument("--lr-all4", type=float, default=1e-4)
    parser.add_argument("--lr-all16-a8", type=float, default=1e-4)
    parser.add_argument("--lr-all16-a32", type=float, default=3e-5)
    args = parser.parse_args()

    eval_spec = json.loads(EVAL_PROMPTS_PATH.read_text(encoding="utf-8"))
    cp_mixed = load_jsonl(args.common_pile_root / "cp-mixed-1000" / "corpus.jsonl")
    cp_inf = load_jsonl(args.common_pile_root / "cp-register-informal" / "corpus.jsonl")
    cp_frm = load_jsonl(args.common_pile_root / "cp-register-formal" / "corpus.jsonl")
    cp_tech = load_jsonl(args.common_pile_root / "cp-topic-tech" / "corpus.jsonl")
    cp_food = load_jsonl(args.common_pile_root / "cp-topic-food-diy" / "corpus.jsonl")
    pt_recs = load_jsonl(args.peertube_corpus)

    sched_dir = args.out_dir / "schedules"
    sched_dir.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, Any]] = []

    def add_run(
        run_id: str,
        *,
        stage: str,
        group: str,
        backbone: str,
        lora_config: str | None,
        objective: str,
        lr: float,
        seed: int,
        checkpoints: list[int],
        schedule: list[dict[str, Any]],
        session_policy: str = "continuous",
        session_boundaries: list[int] | None = None,
        save_snapshots_at: list[int] | None = None,
        use_baseline: bool = True,
        description: str = "",
    ) -> None:
        sched_path = sched_dir / f"{run_id}.json"
        write_json(sched_path, schedule)
        runs.append({
            "kind": "run",
            "run_id": run_id,
            "stage": stage,
            "group": group,
            "backbone": backbone,
            "lora_config": lora_config,
            "objective": objective,
            "lr": lr,
            "seed": seed,
            "checkpoints": checkpoints,
            "schedule_file": f"schedules/{run_id}.json",
            "schedule_sha256": digest(sched_path),
            "exposures": len(schedule),
            "unique_experiences": len({r["experience_id"] for r in schedule}),
            "deliberate_repeats": sum(1 for r in schedule if r.get("is_deliberate_repeat")),
            "textless_count": sum(1 for r in schedule if r.get("is_textless")),
            "session_policy": session_policy,
            "session_boundaries": session_boundaries or [],
            "save_snapshots_at": save_snapshots_at or [],
            "baseline_run": f"base-{backbone}" if use_baseline and objective != "base" else None,
            "description": description,
        })

    def add_plasticity(
        run_id: str,
        *,
        stage: str,
        parent_run: str | None,
        age_exposure: int,
        backbone: str,
        lora_config: str,
        objective: str,
        lr: float,
        fresh_optimizer: bool = False,
        description: str = "",
    ) -> None:
        runs.append({
            "kind": "plasticity",
            "run_id": run_id,
            "stage": stage,
            "group": "effective_plasticity",
            "parent_run": parent_run,
            "age_exposure": age_exposure,
            "backbone": backbone,
            "lora_config": lora_config,
            "objective": objective,
            "lr": lr,
            "probe_steps": 24,
            "fresh_optimizer": fresh_optimizer,
            "seed": 777,
            "description": description,
        })

    # =========================================================================
    # STAGE A: Base control + 50-exposure Architecture & Update-Intensity Pilots
    # =========================================================================
    add_run(
        "base-qwen25-1.5b-instruct",
        stage="stage_a_pilots",
        group="base",
        backbone="qwen25-1.5b-instruct",
        lora_config=None,
        objective="base",
        lr=0.0,
        seed=42,
        checkpoints=[0],
        schedule=[],
        use_baseline=False,
        description="Unchanged Qwen2.5-1.5B-Instruct base control",
    )

    pilot_sched = build_natural_schedule(cp_mixed, total_exposures=50, seed=42, shuffle=False, include_textless=True, phase_label="cp_mixed_pilot50")
    cp_pilot = [0, 10, 25, 50]

    # All 12 required LoRA configurations at established lr=3e-4 (raw objective)
    all_12_configs = [
        "final4_qv_r4",
        "first4_qv_r4",
        "mid4_qv_r4",
        "all28_qv_r4",
        "final4_qv_r28_a56",
        "final4_qv_r28_a8",
        "all28_attn_r4",
        "all28_attn_r13_a26",
        "all28_mlp_r4",
        "all28_all_r4",
        "all28_all_r16_a32",
        "all28_all_r16_a8",
    ]
    for cfg_name in all_12_configs:
        add_run(
            f"pilot-{cfg_name}-raw-3e4",
            stage="stage_a_pilots",
            group="coverage_pilot_3e4",
            backbone="qwen25-1.5b-instruct",
            lora_config=cfg_name,
            objective="raw",
            lr=3e-4,
            seed=42,
            checkpoints=cp_pilot,
            schedule=pilot_sched,
            description=f"50-exp pilot on cp-mixed: {cfg_name} @ 3e-4 (raw)",
        )

    # LR calibration sweep (1e-4 and 3e-5) for broader configurations
    lr_pilots = [
        ("all28_qv_r4", 1e-4, "1e4"),
        ("all28_attn_r13_a26", 1e-4, "1e4"),
        ("all28_mlp_r4", 1e-4, "1e4"),
        ("all28_mlp_r4", 3e-5, "3e5"),
        ("all28_all_r4", 1e-4, "1e4"),
        ("all28_all_r4", 3e-5, "3e5"),
        ("all28_all_r16_a32", 1e-4, "1e4"),
        ("all28_all_r16_a32", 3e-5, "3e5"),
        ("all28_all_r16_a8", 1e-4, "1e4"),
    ]
    for cfg_name, lr, tag in lr_pilots:
        add_run(
            f"pilot-{cfg_name}-raw-{tag}",
            stage="stage_a_pilots",
            group="lr_calibration_pilot",
            backbone="qwen25-1.5b-instruct",
            lora_config=cfg_name,
            objective="raw",
            lr=lr,
            seed=42,
            checkpoints=cp_pilot,
            schedule=pilot_sched,
            description=f"50-exp LR calibration pilot: {cfg_name} @ {lr} (raw)",
        )

    # =========================================================================
    # STAGE B: Longitudinal 0 -> 500 (& 1,000) across Key Architectures + Persistence
    # =========================================================================
    cp_500 = [0, 10, 25, 50, 100, 250, 500]
    cp_1000 = [0, 10, 25, 50, 100, 250, 500, 1000]
    sched_500_s42 = build_natural_schedule(cp_mixed[:500], total_exposures=500, seed=42, shuffle=False, include_textless=True, phase_label="cp_mixed_500")
    sched_500_s43 = build_natural_schedule(cp_mixed[:500], total_exposures=500, seed=43, shuffle=True, include_textless=True, phase_label="cp_mixed_500_s43")
    sched_1000_s42 = build_natural_schedule(cp_mixed, total_exposures=1000, seed=42, shuffle=False, include_textless=True, phase_label="cp_mixed_1000")

    def lr_tag(lr: float) -> str:
        return {3e-4: "3e4", 1e-4: "1e4", 3e-5: "3e5", 1e-5: "1e5"}.get(lr, f"{lr:.0e}")

    # Core 0 -> 500 comparisons (depth, distributed vs concentrated param-matched, attn vs mlp param-matched, all-linear r=4 & r=16)
    long_specs = [
        ("final4_qv_r4", args.lr_final4, 42, [50, 250, 500], "Baseline final-4 Q/V r=4 (78K params)"),
        ("final4_qv_r4", args.lr_final4, 43, [], "Baseline final-4 Q/V r=4 seed 43"),
        ("all28_qv_r4", args.lr_final4, 42, [], "All-28 Q/V r=4 (545K) at matched 3e-4 vs final4_r28"),
        ("all28_qv_r4", args.lr_all28_qv, 42, [50, 250, 500], "All-28 Q/V r=4 (545K) calibrated LR"),
        ("all28_qv_r4", args.lr_all28_qv, 43, [], "All-28 Q/V r=4 calibrated LR seed 43"),
        ("final4_qv_r28_a56", args.lr_final4, 42, [], "Final-4 Q/V r=28 alpha=56 (545K, fixed alpha/r) exact param match"),
        ("final4_qv_r28_a56", args.lr_final4, 43, [], "Final-4 Q/V r=28 alpha=56 seed 43"),
        ("final4_qv_r28_a8", args.lr_final4, 42, [], "Final-4 Q/V r=28 alpha=8 (545K, fixed alpha)"),
        ("all28_attn_r13_a26", args.lr_attn13, 42, [], "Param-matched Attention-only r=13 (3.54M)"),
        ("all28_mlp_r4", args.lr_mlp, 42, [50, 250, 500], "MLP-only r=4 (3.53M, param-matched to attn r=13)"),
        ("all28_all_r4", args.lr_all4, 42, [50, 250, 500], "All-linear r=4 (4.62M) calibrated LR"),
        ("all28_all_r4", args.lr_all4, 43, [], "All-linear r=4 calibrated LR seed 43"),
        ("all28_all_r16_a8", args.lr_all16_a8, 42, [], "All-linear r=16 alpha=8 (18.5M, fixed alpha)"),
        ("all28_all_r16_a32", args.lr_all16_a32, 42, [], "All-linear r=16 alpha=32 (18.5M, fixed alpha/r)"),
    ]
    for cfg_name, lr, seed, snaps, desc in long_specs:
        sched = sched_500_s42 if seed == 42 else sched_500_s43
        add_run(
            f"long500-{cfg_name}-raw-{lr_tag(lr)}-s{seed}",
            stage="stage_b_longitudinal",
            group="longitudinal_500",
            backbone="qwen25-1.5b-instruct",
            lora_config=cfg_name,
            objective="raw",
            lr=lr,
            seed=seed,
            checkpoints=cp_500,
            schedule=sched,
            save_snapshots_at=snaps,
            description=desc,
        )

    # Broad-coverage adapter + AdamW persistence check (196 modules, 4.62M params reloaded at exp 50 & 250!)
    add_run(
        f"long500-all28_all_r4-raw-{lr_tag(args.lr_all4)}-s42-restore",
        stage="stage_b_longitudinal",
        group="persistence_check",
        backbone="qwen25-1.5b-instruct",
        lora_config="all28_all_r4",
        objective="raw",
        lr=args.lr_all4,
        seed=42,
        checkpoints=cp_500,
        schedule=sched_500_s42,
        session_policy="restore",
        session_boundaries=[50, 250],
        description="Adapter + AdamW state persistence check across boundaries (50, 250) on all-linear 4.62M adapter",
    )

    # Extended 1,000 UNIQUE natural CC-BY short videos!
    add_run(
        f"long1000-all28_qv_r4-raw-{lr_tag(args.lr_all28_qv)}-s42",
        stage="stage_b_longitudinal",
        group="longitudinal_1000",
        backbone="qwen25-1.5b-instruct",
        lora_config="all28_qv_r4",
        objective="raw",
        lr=args.lr_all28_qv,
        seed=42,
        checkpoints=cp_1000,
        schedule=sched_1000_s42,
        description="Extended 1,000 unique natural <=90s CC-BY videos on all28_qv_r4",
    )
    add_run(
        f"long1000-all28_all_r4-raw-3e5-s42",
        stage="stage_b_longitudinal",
        group="longitudinal_1000",
        backbone="qwen25-1.5b-instruct",
        lora_config="all28_all_r4",
        objective="raw",
        lr=3e-5,
        seed=42,
        checkpoints=cp_1000,
        schedule=sched_1000_s42,
        description="Extended 1,000 unique natural <=90s CC-BY videos on all28_all_r4 @ 3e-5",
    )

    # =========================================================================
    # STAGE C: Distinct Registers, Distinct Topics, Retention/Re-exposure, and PeerTube Representations
    # =========================================================================
    cp_150 = [0, 10, 25, 50, 100, 150]
    sched_inf = build_natural_schedule(cp_inf, total_exposures=min(150, len(cp_inf)), seed=42, shuffle=True, include_textless=False, phase_label="register_informal")
    sched_frm = build_natural_schedule(cp_frm, total_exposures=min(150, len(cp_frm)), seed=42, shuffle=True, include_textless=False, phase_label="register_formal")
    sched_tech = build_natural_schedule(cp_tech, total_exposures=min(150, len(cp_tech)), seed=42, shuffle=True, include_textless=False, phase_label="topic_tech")
    sched_food = build_natural_schedule(cp_food, total_exposures=min(150, len(cp_food)), seed=42, shuffle=True, include_textless=False, phase_label="topic_food_diy")

    for cfg_name, lr in (("final4_qv_r4", args.lr_final4), ("all28_all_r4", args.lr_all4)):
        add_run(f"stream-informal-{cfg_name}-raw-{lr_tag(lr)}", stage="stage_c_streams", group="register_streams", backbone="qwen25-1.5b-instruct", lora_config=cfg_name, objective="raw", lr=lr, seed=42, checkpoints=cp_150, schedule=sched_inf, description=f"Informal vlog/monologue register ({cfg_name})")
        add_run(f"stream-formal-{cfg_name}-raw-{lr_tag(lr)}", stage="stage_c_streams", group="register_streams", backbone="qwen25-1.5b-instruct", lora_config=cfg_name, objective="raw", lr=lr, seed=42, checkpoints=cp_150, schedule=sched_frm, description=f"Formal lecture/explainer register ({cfg_name})")
        add_run(f"stream-tech-{cfg_name}-raw-{lr_tag(lr)}", stage="stage_c_streams", group="topic_streams", backbone="qwen25-1.5b-instruct", lora_config=cfg_name, objective="raw", lr=lr, seed=42, checkpoints=cp_150, schedule=sched_tech, description=f"Tech/hardware/coding topic stream ({cfg_name})")
        add_run(f"stream-food-{cfg_name}-raw-{lr_tag(lr)}", stage="stage_c_streams", group="topic_streams", backbone="qwen25-1.5b-instruct", lora_config=cfg_name, objective="raw", lr=lr, seed=42, checkpoints=cp_150, schedule=sched_food, description=f"Cooking/food/DIY topic stream ({cfg_name})")

        # Retention & re-exposure: 75 Tech -> 75 Mixed Unrelated -> 30 Tech re-exposure (0 -> 180)
        n_t = min(75, len(cp_tech))
        sched_ret = build_phased_schedule([
            ("tech_acquire", cp_tech[:n_t], n_t, 42),
            ("mixed_intervene", cp_mixed[500:575], 75, 52),
            ("tech_reexpose", cp_tech[:30], 30, 62),
        ])
        add_run(
            f"retain-tech-{cfg_name}-raw-{lr_tag(lr)}",
            stage="stage_c_streams",
            group="retention_reexposure",
            backbone="qwen25-1.5b-instruct",
            lora_config=cfg_name,
            objective="raw",
            lr=lr,
            seed=42,
            checkpoints=[0, 25, n_t, n_t + 25, n_t + 75, n_t + 105],
            schedule=sched_ret,
            description=f"Retention & re-exposure: {n_t} Tech -> 75 Mixed -> 30 Tech ({cfg_name})",
        )

    # Real PeerTube end-to-end ingested videos: compare concat vs source-labelled vs temporally ordered representations!
    for rep_key in ("concat", "labelled", "temporal"):
        pt_formatted = _reformat_peertube_records(pt_recs, rep_key)
        pt_sched = build_natural_schedule(pt_formatted, total_exposures=100, seed=42, shuffle=True, include_textless=True, phase_label=f"peertube_{rep_key}")
        add_run(
            f"peertube-{rep_key}-all28_all_r4-raw-{lr_tag(args.lr_all4)}",
            stage="stage_c_streams",
            group="peertube_representations",
            backbone="qwen25-1.5b-instruct",
            lora_config="all28_all_r4",
            objective="raw",
            lr=args.lr_all4,
            seed=42,
            checkpoints=[0, 10, 25, 50, 100],
            schedule=pt_sched,
            description=f"Actual PeerTube ingested video subset under '{rep_key}' representation",
        )

    # =========================================================================
    # STAGE D: Objectives (raw vs raw_masked_cue vs chat), Controlled Associations/Conflict, & Non-mutating Effective Plasticity
    # =========================================================================
    # Natural stream objective check (chat vs raw on cp-mixed 0->250)
    sched_250 = sched_500_s42[:250]
    cp_250 = [0, 10, 25, 50, 100, 250]
    add_run(f"obj-chat-final4_qv_r4-{lr_tag(args.lr_final4)}", stage="stage_d_obj_assoc_pla", group="objective_natural", backbone="qwen25-1.5b-instruct", lora_config="final4_qv_r4", objective="chat", lr=args.lr_final4, seed=42, checkpoints=cp_250, schedule=sched_250, description="Chat objective on 250 cp-mixed (final4_qv_r4)")
    add_run(f"obj-chat-all28_all_r4-{lr_tag(args.lr_all4)}", stage="stage_d_obj_assoc_pla", group="objective_natural", backbone="qwen25-1.5b-instruct", lora_config="all28_all_r4", objective="chat", lr=args.lr_all4, seed=42, checkpoints=cp_250, schedule=sched_250, description="Chat objective on 250 cp-mixed (all28_all_r4)")

    # Resolving Phase 1 controlled-association token-masking confound: raw vs raw_masked_cue vs chat!
    cp_assoc = [0, 10, 25, 50, 75, 100]
    for obj in ("raw", "raw_masked_cue", "chat"):
        for mode in ("paired_congruent", "paired_conflict", "reversed_congruent"):
            sched = build_controlled_association_schedule(eval_spec, mode=mode, total_exposures=100, conflict_after=50, seed=42)
            add_run(
                f"assoc-{obj}-all28_all_r4-{lr_tag(args.lr_all4)}-{mode.replace('_', '-')}",
                stage="stage_d_obj_assoc_pla",
                group="assoc_objective_confound",
                backbone="qwen25-1.5b-instruct",
                lora_config="all28_all_r4",
                objective=obj,
                lr=args.lr_all4,
                seed=42,
                checkpoints=cp_assoc,
                schedule=sched,
                description=f"Controlled association confound check ({obj}, {mode}, all28_all_r4)",
            )
    # Coverage comparison on controlled associations & conflict (final4 vs all28_attn_r13 vs all28_mlp_r4 under chat!)
    for cfg_name, lr in (("final4_qv_r4", args.lr_final4), ("all28_attn_r13_a26", args.lr_attn13), ("all28_mlp_r4", args.lr_mlp)):
        for mode in ("paired_congruent", "paired_conflict", "reversed_congruent"):
            sched = build_controlled_association_schedule(eval_spec, mode=mode, total_exposures=100, conflict_after=50, seed=42)
            add_run(
                f"assoc-chat-{cfg_name}-{lr_tag(lr)}-{mode.replace('_', '-')}",
                stage="stage_d_obj_assoc_pla",
                group="assoc_coverage_conflict",
                backbone="qwen25-1.5b-instruct",
                lora_config=cfg_name,
                objective="chat",
                lr=lr,
                seed=42,
                checkpoints=cp_assoc,
                schedule=sched,
                description=f"Coverage comparison on controlled associations/conflict ({cfg_name}, chat, {mode})",
            )

    # Non-mutating Effective Plasticity branches at ages 0, 50, 250, 500 (restored AdamW + fresh AdamW ablation at age 500!)
    pla_parents = [
        ("final4_qv_r4", f"long500-final4_qv_r4-raw-{lr_tag(args.lr_final4)}-s42", args.lr_final4),
        ("all28_qv_r4", f"long500-all28_qv_r4-raw-{lr_tag(args.lr_all28_qv)}-s42", args.lr_all28_qv),
        ("all28_mlp_r4", f"long500-all28_mlp_r4-raw-{lr_tag(args.lr_mlp)}-s42", args.lr_mlp),
        ("all28_all_r4", f"long500-all28_all_r4-raw-{lr_tag(args.lr_all4)}-s42", args.lr_all4),
    ]
    for cfg_name, parent_id, lr in pla_parents:
        for age in (0, 50, 250, 500):
            add_plasticity(
                f"plasticity-{cfg_name}-age{age}-restored",
                stage="stage_d_obj_assoc_pla",
                parent_run=None if age == 0 else parent_id,
                age_exposure=age,
                backbone="qwen25-1.5b-instruct",
                lora_config=cfg_name,
                objective="raw_masked_cue",
                lr=lr,
                fresh_optimizer=False,
                description=f"Non-mutating 24-step plasticity probe on pair3 at age {age} ({cfg_name}, restored AdamW)",
            )
        # Fresh AdamW ablation at age 500 to separate AdamW moment conditioning from weight-space plasticity!
        add_plasticity(
            f"plasticity-{cfg_name}-age500-freshopt",
            stage="stage_d_obj_assoc_pla",
            parent_run=parent_id,
            age_exposure=500,
            backbone="qwen25-1.5b-instruct",
            lora_config=cfg_name,
            objective="raw_masked_cue",
            lr=lr,
            fresh_optimizer=True,
            description=f"Non-mutating 24-step plasticity probe at age 500 with fresh AdamW ({cfg_name})",
        )

    # =========================================================================
    # STAGE E: Optional Secondary Experiment — Qwen2.5-1.5B Base vs Instruct
    # =========================================================================
    add_run("base-qwen25-1.5b-base", stage="stage_e_base_model", group="base_vs_instruct", backbone="qwen25-1.5b-base", lora_config=None, objective="base", lr=0.0, seed=42, checkpoints=[0], schedule=[], use_baseline=False, description="Unchanged Qwen2.5-1.5B base (non-instruct) control")
    add_run(f"q15base-mixed250-all28_all_r4-raw-{lr_tag(args.lr_all4)}", stage="stage_e_base_model", group="base_vs_instruct", backbone="qwen25-1.5b-base", lora_config="all28_all_r4", objective="raw", lr=args.lr_all4, seed=42, checkpoints=cp_250, schedule=sched_250, description="Qwen2.5-1.5B base on 250 cp-mixed (all28_all_r4)")
    add_run(f"q15base-informal-all28_all_r4-raw-{lr_tag(args.lr_all4)}", stage="stage_e_base_model", group="base_vs_instruct", backbone="qwen25-1.5b-base", lora_config="all28_all_r4", objective="raw", lr=args.lr_all4, seed=42, checkpoints=cp_150, schedule=sched_inf, description="Qwen2.5-1.5B base on informal register stream")
    add_run(f"q15base-formal-all28_all_r4-raw-{lr_tag(args.lr_all4)}", stage="stage_e_base_model", group="base_vs_instruct", backbone="qwen25-1.5b-base", lora_config="all28_all_r4", objective="raw", lr=args.lr_all4, seed=42, checkpoints=cp_150, schedule=sched_frm, description="Qwen2.5-1.5B base on formal register stream")

    stage_counts: dict[str, int] = {}
    for r in runs:
        stage_counts[r["stage"]] = stage_counts.get(r["stage"], 0) + 1

    matrix = {
        "eval_prompts_sha256": digest(EVAL_PROMPTS_PATH),
        "peertube_corpus_sha256": digest(args.peertube_corpus),
        "calibrated_lrs": {
            "final4_qv_r4": args.lr_final4,
            "all28_qv_r4": args.lr_all28_qv,
            "all28_mlp_r4": args.lr_mlp,
            "all28_attn_r13_a26": args.lr_attn13,
            "all28_all_r4": args.lr_all4,
            "all28_all_r16_a8": args.lr_all16_a8,
            "all28_all_r16_a32": args.lr_all16_a32,
        },
        "total_items": len(runs),
        "stage_counts": stage_counts,
        "runs": runs,
    }
    write_json(args.out_dir / "matrix.json", matrix)
    print(f"Compiled Phase 2 matrix: {len(runs)} total items | stages={stage_counts}", flush=True)


if __name__ == "__main__":
    main()
