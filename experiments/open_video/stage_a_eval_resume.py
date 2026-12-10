"""Eval-only completion pass for Open Video Stage A using verified Run 1 checkpoints."""

import argparse
import os
from pathlib import Path
import shutil
import sys
import tempfile

import torch
from peft import PeftModel
from transformers import AutoProcessor

from experiments.gemma.e01.prepare import verify_metadata
from experiments.gemma.e01.run import GemmaChatTokenizer
from experiments.gemma.validate import (
    adapter_digest, conversation, json_digest, load_foundation, memory, probe_logits, read_json,
    verify_checkpoint,
)
from experiments.open_video.stage_a_prepare import PROBES, validate_inputs
from experiments.open_video.stage_a_run import evaluate_single_state, score_nll_chunked, unload_clean
from reelgpt.run import digest, write_json
from reelgpt.train import frozen_digest

EXPERIMENT = "gemma-open-video-stage-a-eval-resume"
TARGET_RUNS = (
    ("C", 42, [0, 9, 19], [19]),
    ("C", 43, [0, 9, 19], [9, 19]),
)


def parent_contract(payload, manifest, parent_source_revision, run_id, seed, examples, *, arm, parent_step=None):
    protocol = manifest["protocol"]
    return {
        "experiment": protocol["experiment"],
        "source_revision": parent_source_revision,
        "manifest_sha256": digest(payload / "manifest.json"),
        "model_revision": manifest["foundation"]["revision"],
        "dtype": "bfloat16",
        "attention": "eager",
        "loss_path": protocol["loss"],
        "chunk_tokens": protocol["chunk_tokens"],
        "arm": arm,
        "seed": seed,
        "run_id": run_id,
        "parent_step": parent_step,
        "tokens_sha256": json_digest(examples),
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "deterministic": True,
        "tf32": False,
        "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    }


def prepare_resume_payload(stage_a_payload: Path, run1_results: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing resume payload directory: {output_dir}")
    manifest_path = stage_a_payload / "manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("experiment") != "gemma-open-video-stage-a":
        raise ValueError("Source payload is not gemma-open-video-stage-a")
    parent_source_revision = (run1_results / "source-revision").read_text().strip()
    if len(parent_source_revision) != 40:
        raise ValueError(f"Invalid parent source revision: {parent_source_revision}")
    template_check = read_json(run1_results / "evaluation" / "template-check.json")
    base_eval = read_json(run1_results / "evaluation" / "base.json")

    output_dir.mkdir(mode=0o700, parents=True)
    for fname in ("manifest.json", "arms.json", "heldout.json"):
        src = stage_a_payload / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing payload file: {src}")
        shutil.copy2(src, output_dir / fname)

    ckpt_root = output_dir / "checkpoints"
    ckpt_root.mkdir(mode=0o700)
    checkpoint_manifest_hashes = {}
    run_report_hashes = {}
    target_states = []
    for arm, seed, verify_steps, eval_steps in TARGET_RUNS:
        run_id = f"arm-{arm.lower()}-s{seed}"
        report_src = run1_results / f"{run_id}.json"
        if not report_src.is_file():
            raise FileNotFoundError(f"Missing Run 1 report: {report_src}")
        shutil.copy2(report_src, ckpt_root / f"{run_id}.json")
        run_report_hashes[f"{run_id}.json"] = digest(report_src)
        for step in verify_steps:
            src_dir = run1_results / run_id / f"step-{step}"
            dst_dir = ckpt_root / run_id / f"step-{step}"
            if not (src_dir / "manifest.json").is_file():
                raise FileNotFoundError(f"Missing Run 1 checkpoint: {src_dir}")
            shutil.copytree(src_dir, dst_dir)
            checkpoint_manifest_hashes[f"{run_id}/step-{step}"] = digest(src_dir / "manifest.json")
        for step in eval_steps:
            target_states.append(f"{run_id}-step-{step}")

    resume_manifest = {
        "experiment": EXPERIMENT,
        "parent_experiment": manifest["experiment"],
        "parent_source_revision": parent_source_revision,
        "parent_manifest_sha256": digest(manifest_path),
        "parent_foundation_sha256": template_check["foundation_sha256"],
        "parent_base_retention_nll": [r["nll_sum"] for r in base_eval["retention_nll"]],
        "parent_base_ami_nll": [r["nll_sum"] for r in base_eval["ami_heldout_nll"]],
        "run_report_hashes": run_report_hashes,
        "checkpoint_manifest_hashes": checkpoint_manifest_hashes,
        "target_states": target_states,
        "expected_generations": len(target_states) * (
            manifest["protocol"]["evaluation"]["expected_greedy_prompts"]
            + manifest["protocol"]["evaluation"]["expected_sampled_prompts"]
        ),
    }
    write_json(output_dir / "resume-manifest.json", resume_manifest)
    return resume_manifest


def validate_resume_inputs(payload: Path, tokenizer):
    expected_entries = {"manifest.json", "arms.json", "heldout.json", "resume-manifest.json", "checkpoints"}
    if {p.name for p in payload.iterdir()} != expected_entries:
        raise ValueError("Unexpected Stage A eval-resume payload files")
    resume_manifest = read_json(payload / "resume-manifest.json")
    if resume_manifest.get("experiment") != EXPERIMENT:
        raise ValueError(f"Unexpected resume experiment: {resume_manifest.get('experiment')}")
    if digest(payload / "manifest.json") != resume_manifest["parent_manifest_sha256"]:
        raise ValueError("Payload manifest.json digest differs from parent_manifest_sha256")
    with tempfile.TemporaryDirectory() as tmp:
        clean = Path(tmp)
        for fname in ("manifest.json", "arms.json", "heldout.json"):
            (clean / fname).symlink_to((payload / fname).resolve())
        validated = validate_inputs(clean, tokenizer)
    return resume_manifest, validated


def run_eval_resume(model_dir: Path, payload: Path, out: Path) -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Worker GPU does not support native BF16")

    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    resume_manifest, (manifest, encoded_arms, retention_probes, heldout, held_examples) = validate_resume_inputs(
        payload, processor.tokenizer
    )
    if verify_metadata(model_dir) != manifest["model_context"]:
        raise ValueError("Model context limit differs from manifest")

    protocol = manifest["protocol"]
    attention = protocol["evaluation"]["attention"]
    base, load_s = load_foundation(model_dir, attention)
    write_json(out / "evaluate-resume-load.json", {"load_s": load_s, "memory": memory(), "attention": attention})

    base_frozen = frozen_digest(base)
    if base_frozen != resume_manifest["parent_foundation_sha256"]:
        raise ValueError("Foundation SHA-256 differs from Run 1 foundation_sha256")

    probes_spec = read_json(PROBES)
    tokenizer = GemmaChatTokenizer(processor.tokenizer)
    system_message = probes_spec["system_message"]
    prompt_sizes = []
    for rows in probes_spec["prompts"].values():
        for row in rows:
            msgs = conversation(row["prompt"], system_message)
            official, = processor.apply_chat_template(
                msgs, tokenize=True, return_dict=True, add_generation_prompt=True, enable_thinking=False,
            )["input_ids"]
            wrapped = tokenizer.apply_chat_template(
                [{"role": "system", "content": system_message}, {"role": "user", "content": row["prompt"]}],
                tokenize=True, add_generation_prompt=True, return_dict=False,
            )
            if official != wrapped:
                raise ValueError(f"Chat template mismatch on {row['id']}")
            prompt_sizes.append(len(official))

    # Cross-worker mathematical equivalence check on base NLL (takes ~2.6s on L4).
    chunk_tokens = protocol["chunk_tokens"]
    base_ret = [score_nll_chunked(base, p["example"], p["prefix_tokens"], chunk_tokens)["nll_sum"] for p in retention_probes]
    base_ami = [score_nll_chunked(base, ex, 16, chunk_tokens)["nll_sum"] for ex in held_examples]
    ret_diffs = [abs(a - b) for a, b in zip(base_ret, resume_manifest["parent_base_retention_nll"], strict=True)]
    ami_diffs = [abs(a - b) for a, b in zip(base_ami, resume_manifest["parent_base_ami_nll"], strict=True)]
    max_ret_diff = max(ret_diffs)
    max_ami_diff = max(ami_diffs)
    if max_ret_diff > 1e-2 or max_ami_diff > 1e-2:
        raise ValueError(f"Cross-worker base NLL diverged: ret={max_ret_diff}, ami={max_ami_diff}")
    cross_worker_checks = {
        "foundation_sha256_exact": True,
        "prompts_checked": len(prompt_sizes),
        "max_prompt_tokens": max(prompt_sizes),
        "base_retention_nll_max_abs_diff": max_ret_diff,
        "base_ami_nll_max_abs_diff": max_ami_diff,
        "base_retention_nll_exact_zero": max_ret_diff == 0.0,
        "base_ami_nll_exact_zero": max_ami_diff == 0.0,
    }
    print(f"Cross-worker checks passed: ret_diff={max_ret_diff:.6g}, ami_diff={max_ami_diff:.6g}", flush=True)

    eval_dir = out / "evaluation"
    eval_dir.mkdir(exist_ok=True)
    write_json(eval_dir / "cross-worker-check.json", cross_worker_checks)

    ckpt_root = payload / "checkpoints"
    parent_rev = resume_manifest["parent_source_revision"]
    base_probe_logits = {"C": probe_logits(base, encoded_arms["C"])}
    exposure_zero_checks = {}
    verified_checkpoints = []
    states_completed = []

    for arm, seed, verify_steps, eval_steps in TARGET_RUNS:
        examples = encoded_arms[arm]
        run_id = f"arm-{arm.lower()}-s{seed}"
        canonical_id = f"open-video-stage-a-{run_id}"
        report_path = ckpt_root / f"{run_id}.json"
        if digest(report_path) != resume_manifest["run_report_hashes"][f"{run_id}.json"]:
            raise ValueError(f"Run report digest mismatch: {run_id}.json")
        run_report = read_json(report_path)

        parent_step = None
        for ordinal in verify_steps:
            ckpt = ckpt_root / run_id / f"step-{ordinal}"
            key = f"{run_id}/step-{ordinal}"
            if digest(ckpt / "manifest.json") != resume_manifest["checkpoint_manifest_hashes"][key]:
                raise ValueError(f"Checkpoint manifest digest mismatch: {key}")
            binding = parent_contract(
                payload, manifest, parent_rev, canonical_id, seed, examples, arm=arm, parent_step=parent_step,
            )
            verify_checkpoint(ckpt, binding, ordinal)
            state = torch.load(ckpt / "optimizer.pt", map_location="cpu", weights_only=True)["state"]
            steps_seen = {int(v["step"].item()) for v in state.values()}
            if (ordinal and (steps_seen != {ordinal} or len(state) != 16)) or (not ordinal and state):
                raise ValueError(f"AdamW state mismatch on {key}")
            verified_checkpoints.append(key)
            parent_step = ordinal

            if ordinal == 0:
                model = PeftModel.from_pretrained(base, ckpt, is_trainable=False, local_files_only=True)
                model.eval()
                reloaded_digest = adapter_digest(model)
                reloaded_logits = probe_logits(model, examples)
                if reloaded_digest != run_report["initial"]["adapter_sha256"] or reloaded_logits != base_probe_logits[arm]:
                    raise ValueError(f"Exposure-zero reload equivalence failed: {run_id}")
                exposure_zero_checks[run_id] = {
                    "adapter_sha256": reloaded_digest,
                    "matches_base_logits": True,
                    "optimizer_slots": 0,
                }
                print(f"Verified exposure-0 checkpoint: {run_id}", flush=True)
                base = unload_clean(model)
                if frozen_digest(base) != base_frozen:
                    raise ValueError(f"Foundation digest changed after verifying {key}")
            elif ordinal in eval_steps:
                model = PeftModel.from_pretrained(base, ckpt, is_trainable=False, local_files_only=True)
                model.eval()
                state_id = f"{run_id}-step-{ordinal}"
                print(f"Evaluating resumed state ({len(states_completed) + 1}/{len(resume_manifest['target_states'])}): {state_id}", flush=True)
                res = evaluate_single_state(
                    model, tokenizer, probes_spec, protocol, retention_probes, heldout, held_examples,
                    state_id, ordinal,
                )
                write_json(eval_dir / f"{state_id}.json", res)
                states_completed.append(state_id)
                base = unload_clean(model)
                if frozen_digest(base) != base_frozen:
                    raise ValueError(f"Foundation digest changed after evaluating {state_id}")

    total_gens = sum(
        read_json(eval_dir / f"{sid}.json")["greedy_count"] + read_json(eval_dir / f"{sid}.json")["sampled_count"]
        for sid in states_completed
    )
    if states_completed != resume_manifest["target_states"] or total_gens != resume_manifest["expected_generations"]:
        raise ValueError(f"Incomplete resume evaluation: states={states_completed}, gens={total_gens}")
    write_json(out / "completed-resume.json", {
        "experiment": EXPERIMENT,
        "parent_source_revision": parent_rev,
        "resume_source_revision": os.environ["REELGPT_SOURCE_REVISION"],
        "parent_manifest_sha256": resume_manifest["parent_manifest_sha256"],
        "foundation_sha256": base_frozen,
        "cross_worker_checks": cross_worker_checks,
        "verified_checkpoints": verified_checkpoints,
        "exposure_zero_checks": exposure_zero_checks,
        "states_completed": states_completed,
        "total_generations": total_gens,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd")
    prep = sub.add_parser("prepare")
    prep.add_argument("stage_a_payload", type=Path)
    prep.add_argument("run1_results", type=Path)
    prep.add_argument("output_dir", type=Path)

    if len(sys.argv) >= 2 and sys.argv[1] == "prepare":
        args = parser.parse_args()
        manifest = prepare_resume_payload(args.stage_a_payload, args.run1_results, args.output_dir)
        print(f"Prepared resume payload: {args.output_dir} (states={manifest['target_states']}, gens={manifest['expected_generations']})")
        return

    wparser = argparse.ArgumentParser(description=__doc__)
    for name in ("model_dir", "payload", "output"):
        wparser.add_argument(name, type=Path)
    args = wparser.parse_args()
    run_eval_resume(args.model_dir, args.payload, args.output)


if __name__ == "__main__":
    main()
