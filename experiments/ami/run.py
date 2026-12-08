"""Run the two-seed AMI control using the Phase 2 training loop."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import GenerationConfig

from experiments.phase2.train_eval import BACKBONES, build_phase2_training_example, run_phase2_experiment
from reelgpt.run import digest, write_json

CHECKPOINTS = (50, 100, 200, 320)
SEEDS = (42, 43)
BACKBONE = "qwen25-1.5b-instruct"
PROBES = Path(__file__).with_name("probes.json")
EARLY = (4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48)
LATE = (208, 217, 226, 235, 244, 253, 262, 271, 280, 289, 298, 307)
PREFIX = 16
SUFFIX = 32


def read_bundle(payload):
    manifest = json.loads((payload / "manifest.json").read_text())
    if manifest["scope"] != "private transcript research training" or manifest["licence"] != "CC BY 4.0":
        raise ValueError("Unexpected data permission")
    if manifest["tokenizer_revision"] != BACKBONES[BACKBONE]["revision"]:
        raise ValueError("Unexpected tokenizer revision")
    if set(manifest["files"]) != {"schedule.json", "heldout.json"}:
        raise ValueError("Unexpected payload files")
    if {path.name for path in payload.iterdir()} != {"manifest.json", *manifest["files"]}:
        raise ValueError("Unexpected payload content")
    for name, expected in manifest["files"].items():
        if digest(payload / name) != expected:
            raise ValueError(f"Bundle integrity failure for {name}")
    schedule = json.loads((payload / "schedule.json").read_text())
    heldout = json.loads((payload / "heldout.json").read_text())
    if [row["exposure_index"] for row in schedule] != list(range(1, 321)) or len(heldout) != 16:
        raise ValueError("Incomplete exposure or held-out list")
    if {row["phase"] for row in schedule} & {row["phase"] for row in heldout}:
        raise ValueError("Meeting split contains overlap")
    if any(row["partition"] != split or row["rights_ref"] != "ami-manual-cc-by-4.0"
           for split, rows in (("train", schedule), ("heldout", heldout)) for row in rows):
        raise ValueError("Unexpected row permission or split")
    return manifest, schedule, heldout


@torch.inference_mode()
def evaluate_transcripts(model, tokenizer, exposure, cohorts):
    device = next(model.parameters()).device
    model.eval()
    results = {}
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for name, cohort in cohorts.items():
        evaluations = []
        for i, row in enumerate(cohort):
            ex = build_phase2_training_example(tokenizer, objective="raw", target_text=row["target_text"],
                                               cue=None, system_message="", max_target_tokens=256)
            if ex["target_text_tokens"] != row["target_tokens"]:
                raise ValueError("Token count differs from the frozen AMI manifest")
            ids = torch.tensor([ex["input_ids"]], device=device)
            labels = torch.tensor([ex["labels"]], device=device)
            logits = model(ids, use_cache=False).logits[:, :-1].float()
            token_nll = F.cross_entropy(logits[0], labels[0, 1:], reduction="none")
            score = {
                "experience_id": row["experience_id"],
                "original_exposure": row.get("original_exposure", row.get("exposure_index")),
                "seen_by_checkpoint": bool(row.get("exposure_index", 321) <= exposure),
                "whole_nll_sum": token_nll.sum().item(), "whole_tokens": token_nll.numel(),
                "after_prefix_nll_sum": token_nll[PREFIX:].sum().item(), "after_prefix_tokens": token_nll[PREFIX:].numel(),
            }
            if i % 2 == 0 and name != "late_train":
                prefix = ids[:, :PREFIX + 1]
                config = GenerationConfig(
                    max_new_tokens=SUFFIX, do_sample=False, pad_token_id=pad_id,
                    eos_token_id=model.generation_config.eos_token_id,
                )
                generated = model.generate(
                    prefix, attention_mask=torch.ones_like(prefix), generation_config=config, use_model_defaults=False,
                )[0].tolist()[PREFIX + 1:]
                expected = ex["input_ids"][PREFIX + 1:PREFIX + 1 + SUFFIX]
                first_error = next((j for j, (a, b) in enumerate(zip(generated, expected)) if a != b), None)
                score["prefix_completion"] = {
                    "supplied_prefix_tokens": PREFIX, "generated_token_ids": generated,
                    "raw_decode": tokenizer.decode(generated, skip_special_tokens=False),
                    "leading_match_tokens": min(len(expected), len(generated)) if first_error is None else first_error,
                }
            evaluations.append(score)
        results[name] = evaluations
    return results


def transcript_cohorts(schedule, heldout, original_positions=None):
    indexed = {row["exposure_index"]: row for row in schedule}
    if original_positions is not None:
        indexed = {original_positions[row["experience_id"]]: dict(row, original_exposure=original_positions[row["experience_id"]])
                   for row in schedule}
    return {"early_train": [indexed[i] for i in EARLY],
            "late_train": [indexed[i] for i in LATE], "heldout": heldout}


def run_arm(payload, output, arm, *, baseline_dir=None, original_positions=None, extra_snapshots=()):
    manifest, schedule, heldout = read_bundle(payload)
    cohorts = transcript_cohorts(schedule, heldout, original_positions)
    base = arm == "base"
    seed = 42 if base else int(arm.rsplit("-", 1)[1])
    report = run_phase2_experiment(
        output_dir=output / arm, run_id=f"ami-{arm}", backbone=BACKBONE,
        lora_config_name=None if base else "final4_qv_r4", objective="base" if base else "raw",
        learning_rate=3e-4, schedule=[] if base else schedule, checkpoints=list(CHECKPOINTS),
        seed=seed, device_name="cuda", dtype_name="bfloat16", eval_prompts_path=PROBES,
        baseline_dir=None if base else (baseline_dir or output / "base"),
        save_snapshots_at=[] if base else sorted({*CHECKPOINTS, *extra_snapshots}),
        metadata={"ami_input": manifest, "input_manifest_sha256": digest(payload / "manifest.json")},
        checkpoint_evaluator=lambda model, tokenizer, exposure: evaluate_transcripts(model, tokenizer, exposure, cohorts),
    )
    if not base:
        tokens = sum(row["supervised_tokens"] for row in report["steps"])
        if len(report["steps"]) != 320 or tokens != manifest["supervised_tokens_per_seed"]:
            raise ValueError("Observed training differs from the frozen AMI schedule")
    write_json(output / f"{arm}-verified.json", {
        "seed": seed, "frozen_unchanged": report["complete"]["frozen_unchanged"],
        "checkpoints": [row["exposure"] for row in report["observations"]],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("payload", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("arm", choices=("base", *(f"seed-{seed}" for seed in SEEDS)))
    args = parser.parse_args()
    run_arm(args.payload, args.output, args.arm)


if __name__ == "__main__":
    main()
