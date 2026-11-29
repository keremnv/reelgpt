"""Compile the prioritized overnight experimental matrix and deterministic schedules."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiments.longitudinal.controlled_associations import (
    build_controlled_association_schedule,
    build_multiset_order_schedules,
    build_natural_schedule,
    build_phased_schedule,
    load_jsonl,
)
from experiments.longitudinal.train_eval import EVAL_PROMPTS_PATH
from reelgpt.run import digest, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-corpus", type=Path, required=True, help="Ingested video corpus.jsonl")
    parser.add_argument("--text-root", type=Path, required=True, help="Root dir with text-diverse-500, text-topic-coffee, text-topic-guitar")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for schedules/ and matrix.json")
    args = parser.parse_args()

    eval_spec = json.loads(EVAL_PROMPTS_PATH.read_text(encoding="utf-8"))
    video_recs = load_jsonl(args.video_corpus)
    text_div = load_jsonl(args.text_root / "text-diverse-500" / "corpus.jsonl")
    text_coffee = load_jsonl(args.text_root / "text-topic-coffee" / "corpus.jsonl")
    text_guitar = load_jsonl(args.text_root / "text-topic-guitar" / "corpus.jsonl")

    # Select rich single & 5-clip subsets from video-ingested corpus for repeated-experience experiments.
    text_videos = [
        r for r in video_recs
        if r.get("has_text") and not r.get("accidental_duplicate_of") and len((r.get("training_text") or "").split()) >= 12
    ]
    if len(text_videos) < 5:
        text_videos = [r for r in video_recs if r.get("has_text") and not r.get("accidental_duplicate_of")]

    sched_dir = args.out_dir / "schedules"
    sched_dir.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, Any]] = []

    def add_run(
        run_id: str,
        *,
        tier: str,
        group: str,
        backbone: str,
        objective: str,
        lr: float,
        seed: int,
        checkpoints: list[int],
        schedule: list[dict[str, Any]],
        session_policy: str = "continuous",
        session_boundaries: list[int] | None = None,
        use_baseline: bool = True,
        description: str = "",
    ) -> None:
        sched_path = sched_dir / f"{run_id}.json"
        write_json(sched_path, schedule)
        runs.append({
            "run_id": run_id,
            "tier": tier,
            "group": group,
            "backbone": backbone,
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
            "baseline_run": f"base-{backbone}" if use_baseline and objective != "base" else None,
            "description": description,
        })

    # --- Tier 0: Base controls ---
    add_run("base-qwen25-0.5b", tier="tier0", group="base", backbone="qwen25-0.5b", objective="base", lr=0.0, seed=42, checkpoints=[0], schedule=[], use_baseline=False, description="Unchanged Qwen2.5-0.5B-Instruct base control")

    # --- Tier 1: Core objective x LR sweep on real video-ingested corpus (0..100, 2 seeds) ---
    for obj in ("raw", "chat"):
        for lr, lr_tag in ((1e-4, "1e4"), (3e-4, "3e4"), (1e-3, "1e3")):
            for seed in (42, 43):
                sched = build_natural_schedule(video_recs, total_exposures=100, seed=seed, shuffle=True, include_textless=True, phase_label="video_diverse")
                add_run(
                    f"vid-{obj}-{lr_tag}-s{seed}",
                    tier="tier1_sweep",
                    group="objective_lr_sweep",
                    backbone="qwen25-0.5b",
                    objective=obj,
                    lr=lr,
                    seed=seed,
                    checkpoints=[0, 5, 10, 25, 50, 100],
                    schedule=sched,
                    description=f"Real video-ingested stream ({obj}, lr={lr}, seed={seed})",
                )
    # GPU session-restoration verification (adapter + AdamW restored at exposures 10, 25, 50 vs continuous)
    sched_restore = build_natural_schedule(video_recs, total_exposures=100, seed=42, shuffle=True, include_textless=True, phase_label="video_diverse")
    add_run(
        "vid-raw-3e4-s42-restore",
        tier="tier1_sweep",
        group="session_policy",
        backbone="qwen25-0.5b",
        objective="raw",
        lr=3e-4,
        seed=42,
        checkpoints=[0, 5, 10, 25, 50, 100],
        schedule=sched_restore,
        session_policy="restore",
        session_boundaries=[10, 25, 50],
        description="Session boundary restoration check (adapter + AdamW state reloaded at 10, 25, 50)",
    )

    # --- Tier 2: Longitudinal 250/500 scaling & deliberate repeated individual experiences ---
    cp_500 = [0, 5, 10, 25, 50, 100, 250, 500]
    for obj, lr, lr_tag, seed in (
        ("raw", 1e-4, "1e4", 42),
        ("raw", 3e-4, "3e4", 42),
        ("raw", 3e-4, "3e4", 43),
        ("chat", 3e-4, "3e4", 42),
        ("chat", 1e-4, "1e4", 42),
    ):
        sched = build_natural_schedule(text_div, total_exposures=500, seed=seed, shuffle=True, include_textless=False, phase_label="text_diverse_500")
        add_run(
            f"txt500-{obj}-{lr_tag}-s{seed}",
            tier="tier2_longitudinal",
            group="long_unique_text_500",
            backbone="qwen25-0.5b",
            objective=obj,
            lr=lr,
            seed=seed,
            checkpoints=cp_500,
            schedule=sched,
            description=f"500 unique natural text-only experiences ({obj}, lr={lr}, seed={seed})",
        )

    for obj, lr, lr_tag in (("raw", 1e-4, "1e4"), ("raw", 3e-4, "3e4"), ("chat", 3e-4, "3e4")):
        sched = build_natural_schedule(video_recs, total_exposures=500, seed=42, shuffle=True, include_textless=True, phase_label="video_500_cycled")
        add_run(
            f"vid500-{obj}-{lr_tag}-s42",
            tier="tier2_longitudinal",
            group="long_video_500",
            backbone="qwen25-0.5b",
            objective=obj,
            lr=lr,
            seed=42,
            checkpoints=cp_500,
            schedule=sched,
            description=f"Real video-ingested corpus extended to 500 exposures with logged deliberate repeats ({obj}, lr={lr})",
        )

    # Repeated individual experiences (1 clip x 100, 5 clips x 20)
    sched_rep1 = build_natural_schedule(text_videos[:1], total_exposures=100, seed=42, shuffle=False, include_textless=False, phase_label="repeat_single_video")
    sched_rep5 = build_natural_schedule(text_videos[:5], total_exposures=100, seed=42, shuffle=False, include_textless=False, phase_label="repeat_five_videos")
    add_run("rep1-vid-raw-3e4-s42", tier="tier2_longitudinal", group="repeated_individual", backbone="qwen25-0.5b", objective="raw", lr=3e-4, seed=42, checkpoints=[0, 5, 10, 25, 50, 100], schedule=sched_rep1, description="Single video-ingested experience repeated 100 times")
    add_run("rep5-vid-raw-3e4-s42", tier="tier2_longitudinal", group="repeated_individual", backbone="qwen25-0.5b", objective="raw", lr=3e-4, seed=42, checkpoints=[0, 5, 10, 25, 50, 100], schedule=sched_rep5, description="Five video-ingested experiences cycled 20 times (100 exposures)")
    add_run("rep5-vid-chat-3e4-s42", tier="tier2_longitudinal", group="repeated_individual", backbone="qwen25-0.5b", objective="chat", lr=3e-4, seed=42, checkpoints=[0, 5, 10, 25, 50, 100], schedule=sched_rep5, description="Five video-ingested experiences cycled 20 times under chat objective")

    # --- Tier 3: Sustained single topic, intervening unrelated + re-exposure, identical multiset order ---
    for obj, lr, lr_tag in (("raw", 1e-4, "1e4"), ("raw", 3e-4, "3e4"), ("raw", 1e-3, "1e3"), ("chat", 3e-4, "3e4")):
        sched = build_natural_schedule(text_coffee, total_exposures=100, seed=42, shuffle=True, include_textless=False, phase_label="sustained_coffee")
        add_run(
            f"topic-coffee-{obj}-{lr_tag}-s42",
            tier="tier3_dynamics",
            group="sustained_topic",
            backbone="qwen25-0.5b",
            objective=obj,
            lr=lr,
            seed=42,
            checkpoints=[0, 5, 10, 25, 50, 100],
            schedule=sched,
            description=f"Sustained Topic A (coffee/espresso) 100 unique experiences ({obj}, lr={lr})",
        )
    sched_gtr = build_natural_schedule(text_guitar, total_exposures=100, seed=42, shuffle=True, include_textless=False, phase_label="sustained_guitar")
    add_run("topic-guitar-raw-3e4-s42", tier="tier3_dynamics", group="sustained_topic", backbone="qwen25-0.5b", objective="raw", lr=3e-4, seed=42, checkpoints=[0, 5, 10, 25, 50, 100], schedule=sched_gtr, description="Sustained Topic B (guitar/music gear) 100 unique experiences")

    # Retention + interference + re-exposure: 50 Coffee -> 50 Diverse Unrelated -> 25 Coffee re-exposure
    cp_ret = [0, 5, 10, 25, 50, 60, 75, 100, 105, 110, 125]
    for obj, seed in (("raw", 42), ("raw", 43), ("chat", 42)):
        sched_ret = build_phased_schedule([
            ("coffee_acquire", text_coffee[:50], 50, seed),
            ("unrelated_intervene", text_div[:50], 50, seed + 10),
            ("coffee_reexpose", text_coffee[:25], 25, seed + 20),
        ])
        add_run(
            f"retain-reexp-{obj}-3e4-s{seed}",
            tier="tier3_dynamics",
            group="retention_reexposure",
            backbone="qwen25-0.5b",
            objective=obj,
            lr=3e-4,
            seed=seed,
            checkpoints=cp_ret,
            schedule=sched_ret,
            description=f"50 coffee -> 50 unrelated diverse -> 25 coffee re-exposure ({obj}, seed={seed})",
        )

    # Identical multiset (exact same 50 Coffee + 50 Guitar) in 3 different orders!
    for seed in (42, 43):
        orders = build_multiset_order_schedules(text_coffee, text_guitar, per_topic=50, seed=seed)
        for key, label in (
            ("order_a_then_b", "order-coffee-then-guitar"),
            ("order_b_then_a", "order-guitar-then-coffee"),
            ("order_interleaved", "order-interleaved"),
        ):
            if seed == 43 and key == "order_interleaved":
                continue
            add_run(
                f"{label}-raw-3e4-s{seed}",
                tier="tier3_dynamics",
                group="order_effects",
                backbone="qwen25-0.5b",
                objective="raw",
                lr=3e-4,
                seed=seed,
                checkpoints=[0, 25, 50, 75, 100],
                schedule=orders[key],
                description=f"Identical 100-item multiset ({key}, raw, lr=3e-4, seed={seed})",
            )

    # --- Tier 4: Separate Controlled Association Diagnostic WITH Continued-Congruent Controls ---
    cp_assoc = [0, 5, 10, 25, 50, 55, 60, 75, 100]
    cp_assoc_reexp = [0, 5, 10, 25, 50, 55, 60, 75, 100, 105, 110, 125]
    # Full 5-arm causal design under chat @ 3e-4 (seed 42) + re-exposure back to original on paired_conflict!
    for mode, total, reexp, cps in (
        ("paired_congruent", 100, None, cp_assoc),
        ("paired_conflict", 125, 100, cp_assoc_reexp),
        ("reversed_congruent", 100, None, cp_assoc),
        ("reversed_conflict", 100, None, cp_assoc),
        ("vocab_only", 100, None, cp_assoc),
    ):
        sched = build_controlled_association_schedule(eval_spec, mode=mode, total_exposures=total, conflict_after=50, reexpose_after=reexp, seed=42)
        add_run(
            f"assoc-chat-3e4-{mode.replace('_', '-')}-s42",
            tier="tier4_associations",
            group="controlled_associations",
            backbone="qwen25-0.5b",
            objective="chat",
            lr=3e-4,
            seed=42,
            checkpoints=cps,
            schedule=sched,
            description=f"Controlled association diagnostic (chat, lr=3e-4, mode={mode}, seed=42)",
        )
    # Seed 43 replication on chat @ 3e-4
    for mode in ("paired_congruent", "paired_conflict", "reversed_congruent"):
        sched = build_controlled_association_schedule(eval_spec, mode=mode, total_exposures=100, conflict_after=50, seed=43)
        add_run(
            f"assoc-chat-3e4-{mode.replace('_', '-')}-s43",
            tier="tier4_associations",
            group="controlled_associations",
            backbone="qwen25-0.5b",
            objective="chat",
            lr=3e-4,
            seed=43,
            checkpoints=cp_assoc,
            schedule=sched,
            description=f"Controlled association replication (chat, lr=3e-4, mode={mode}, seed=43)",
        )
    # Raw objective comparison & LR sensitivity on controlled associations
    for mode in ("paired_congruent", "paired_conflict", "reversed_congruent"):
        sched = build_controlled_association_schedule(eval_spec, mode=mode, total_exposures=100, conflict_after=50, seed=42)
        add_run(
            f"assoc-raw-3e4-{mode.replace('_', '-')}-s42",
            tier="tier4_associations",
            group="controlled_associations",
            backbone="qwen25-0.5b",
            objective="raw",
            lr=3e-4,
            seed=42,
            checkpoints=cp_assoc,
            schedule=sched,
            description=f"Controlled association objective check (raw, lr=3e-4, mode={mode}, seed=42)",
        )
    for lr, lr_tag in ((1e-4, "1e4"), (1e-3, "1e3")):
        for mode in ("paired_conflict", "reversed_congruent"):
            sched = build_controlled_association_schedule(eval_spec, mode=mode, total_exposures=100, conflict_after=50, seed=42)
            add_run(
                f"assoc-chat-{lr_tag}-{mode.replace('_', '-')}-s42",
                tier="tier4_associations",
                group="controlled_associations",
                backbone="qwen25-0.5b",
                objective="chat",
                lr=lr,
                seed=42,
                checkpoints=cp_assoc,
                schedule=sched,
                description=f"Controlled association LR check (chat, lr={lr}, mode={mode}, seed=42)",
            )

    # --- Tier 5: Secondary larger text-only backbone (Qwen2.5-1.5B-Instruct) ---
    add_run("base-qwen25-1.5b", tier="tier5_backbone_15b", group="base", backbone="qwen25-1.5b", objective="base", lr=0.0, seed=42, checkpoints=[0], schedule=[], use_baseline=False, description="Unchanged Qwen2.5-1.5B-Instruct base control")
    for obj, lr, lr_tag in (("raw", 3e-4, "3e4"), ("chat", 3e-4, "3e4"), ("raw", 1e-4, "1e4")):
        sched = build_natural_schedule(video_recs, total_exposures=100, seed=42, shuffle=True, include_textless=True, phase_label="video_diverse")
        add_run(
            f"q15b-vid-{obj}-{lr_tag}-s42",
            tier="tier5_backbone_15b",
            group="secondary_backbone",
            backbone="qwen25-1.5b",
            objective=obj,
            lr=lr,
            seed=42,
            checkpoints=[0, 5, 10, 25, 50, 100],
            schedule=sched,
            description=f"Secondary 1.5B backbone on real video-ingested stream ({obj}, lr={lr})",
        )
    sched_cof_15 = build_natural_schedule(text_coffee, total_exposures=100, seed=42, shuffle=True, include_textless=False, phase_label="sustained_coffee")
    add_run("q15b-topic-coffee-raw-3e4-s42", tier="tier5_backbone_15b", group="secondary_backbone", backbone="qwen25-1.5b", objective="raw", lr=3e-4, seed=42, checkpoints=[0, 5, 10, 25, 50, 100], schedule=sched_cof_15, description="Secondary 1.5B backbone on sustained Topic A (coffee)")
    for mode in ("paired_congruent", "paired_conflict", "reversed_congruent"):
        sched = build_controlled_association_schedule(eval_spec, mode=mode, total_exposures=100, conflict_after=50, seed=42)
        add_run(
            f"q15b-assoc-chat-3e4-{mode.replace('_', '-')}-s42",
            tier="tier5_backbone_15b",
            group="secondary_backbone",
            backbone="qwen25-1.5b",
            objective="chat",
            lr=3e-4,
            seed=42,
            checkpoints=cp_assoc,
            schedule=sched,
            description=f"Secondary 1.5B backbone on controlled associations ({mode})",
        )

    matrix = {
        "eval_prompts_sha256": digest(EVAL_PROMPTS_PATH),
        "video_corpus_sha256": digest(args.video_corpus),
        "total_runs": len(runs),
        "runs": runs,
    }
    write_json(args.out_dir / "matrix.json", matrix)
    print(f"Built experimental matrix with {len(runs)} runs at {args.out_dir / 'matrix.json'}", flush=True)


if __name__ == "__main__":
    main()
