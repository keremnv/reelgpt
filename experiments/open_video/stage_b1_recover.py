"""Surgical bit-exact Stage B.1 recovery: reproduce all 16 checkpoints + evaluate missing b5b-s43-step-32."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch
from peft import PeftModel
from transformers import AutoProcessor

from experiments.gemma.e01.prepare import verify_metadata
from experiments.gemma.e01.run import GemmaChatTokenizer
from experiments.gemma.validate import (
    adapter_digest, conversation, load_foundation, memory, probe_logits, read_json, verify_checkpoint,
)
from experiments.open_video.stage_a2_prepare import PROBES
from experiments.open_video.stage_b1_prepare import validate_inputs
from experiments.open_video.stage_b1_run import (
    check_parity, contract_for, evaluate_single_state, run_fresh_arm, score_nll_suite, unload_clean_b1,
)
from reelgpt.run import digest, write_json
from reelgpt.train import frozen_digest

RECOVER_EXPERIMENT = "gemma-open-video-stage-b1-recover"
MODES = ("train-recover", "eval-recover")


def prepare_recovery_payload(
    base_payload: Path,
    run1_dir: Path,
    output: Path,
    *,
    skip_eval: bool = False,
):
    """Build recovery payload pinning Run 1 exact SHA-256s for all 48 checkpoints + b5b-s42 NLL parity."""
    run1_results = run1_dir / "collected" / "results"
    sha_lines = (run1_dir / "collected" / "output.sha256").read_text().splitlines()
    run1_sha = {}
    for line in sha_lines:
        h, rel = line.split(None, 1)
        rel = rel.strip()
        if rel.startswith("results/") and (rel.endswith(".safetensors") or rel.endswith(".pt")):
            if not rel.startswith("results/smoke-checkpoint-"):
                run1_sha[rel[len("results/"):]] = h

    b5b_s42_eval = read_json(run1_results / "evaluation" / "b5b-s42-step-32.json")
    b5b_s42_refs = {
        "food_32_nll_sums": [r["nll_sum"] for r in b5b_s42_eval["food_retention_nll"]],
        "scitech_32_nll_sums": [r["nll_sum"] for r in b5b_s42_eval["scitech_retention_nll"]],
        "ami_16_nll_sums": [r["nll_sum"] for r in b5b_s42_eval["ami_heldout_nll"]],
    }

    if output.exists():
        shutil.rmtree(output)
    shutil.copytree(base_payload, output)
    recover_manifest = {
        "experiment": RECOVER_EXPERIMENT,
        "parent_run_source_revision": (run1_results / "source-revision").read_text().strip(),
        "parent_output_sha256_digest": digest(run1_dir / "collected" / "output.sha256"),
        "expected_binary_files_sha256": run1_sha,
        "parity_check_state": "b5b-s42-step-32",
        "parity_check_refs": b5b_s42_refs,
        "target_eval_state": "b5b-s43-step-32",
        "skip_eval": skip_eval,
    }
    write_json(output / "recover-manifest.json", recover_manifest)
    print(f"Prepared Stage B.1 recovery payload at {output} ({len(run1_sha)} pinned binary checkpoint hashes)")


def run_train_recover(base, payload, out, manifest, recover_manifest, examples):
    base_frozen = frozen_digest(base)
    if base_frozen != manifest["stage_a2_baseline"]["foundation_sha256"]:
        raise ValueError("Foundation weights digest differs from Stage A.2/B.1 baseline")
    protocol = manifest["protocol"]
    expected_sha = recover_manifest["expected_binary_files_sha256"]

    verified_adapters = 0
    verified_optimizers = 0
    verified_rngs = 0
    rng_diffs = []
    for arm in protocol["train_order"]:
        for seed in protocol["seeds"]:
            run_id = f"{arm.lower()}-s{seed}"
            base = run_fresh_arm(base, base_frozen, payload, out, manifest, arm, seed, examples)
            for ordinal in (0, *protocol["checkpoints"]):
                for fname in ("adapter_model.safetensors", "optimizer.pt", "rng.pt"):
                    rel = f"{run_id}/step-{ordinal}/{fname}"
                    actual = digest(out / rel)
                    exp = expected_sha[rel]
                    if fname in ("adapter_model.safetensors", "optimizer.pt"):
                        if actual != exp:
                            raise ValueError(f"Bit-exact mismatch vs Run 1 on {rel}: {actual} != {exp}")
                        if fname == "adapter_model.safetensors":
                            verified_adapters += 1
                        else:
                            verified_optimizers += 1
                    else:
                        if actual == exp:
                            verified_rngs += 1
                        else:
                            rng_diffs.append(rel)

    write_json(out / "recover-bit-exact-check.json", {
        "parent_run_source_revision": recover_manifest["parent_run_source_revision"],
        "verified_adapters_exact": verified_adapters,
        "verified_optimizers_exact": verified_optimizers,
        "verified_rngs_exact": verified_rngs,
        "rng_diffs": rng_diffs,
        "all_weights_and_optimizers_bit_exact": (verified_adapters == 48 and verified_optimizers == 48),
    })
    print(
        f"Bit-exact checkpoint verification PASSED vs Run 1: "
        f"{verified_adapters}/48 adapters, {verified_optimizers}/48 optimizers, {verified_rngs}/48 rngs",
        flush=True,
    )


def run_eval_recover(base, processor, payload, out, manifest, recover_manifest, examples, food_ret, scitech_ret, heldout, held_examples):
    probes_spec = read_json(PROBES)
    protocol = manifest["protocol"]
    tokenizer = GemmaChatTokenizer(processor.tokenizer)
    system_message = probes_spec["system_message"]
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

    base_frozen = frozen_digest(base)
    if base_frozen != manifest["stage_a2_baseline"]["foundation_sha256"]:
        raise ValueError("Foundation weights digest differs from baseline")

    eval_dir = out / "evaluation"
    eval_dir.mkdir()

    # 1. Verify b5b-s42-step-32 cross-worker NLL parity vs Run 1.
    print("Verifying Run 1 cross-worker parity on b5b-s42-step-32", flush=True)
    b5b_spec = protocol["arms"]["B5b"]
    ckpt42 = out / "b5b-s42" / "step-32"
    verify_checkpoint(
        ckpt42,
        contract_for(payload, manifest, "open-video-stage-b1-b5b-s42", 42, examples, arm="B5b", arm_spec=b5b_spec, parent_step=16),
        32,
    )
    m42 = PeftModel.from_pretrained(base, ckpt42, is_trainable=False, local_files_only=True)
    m42.eval()
    f_s, s_s, a_s = score_nll_suite(m42, protocol, food_ret, scitech_ret, heldout, held_examples, 32)
    refs = recover_manifest["parity_check_refs"]
    p42 = {
        "food_max_abs_diff": check_parity(f_s, refs["food_32_nll_sums"], "b5b-s42/food"),
        "scitech_max_abs_diff": check_parity(s_s, refs["scitech_32_nll_sums"], "b5b-s42/scitech"),
        "ami_max_abs_diff": check_parity(a_s, refs["ami_16_nll_sums"], "b5b-s42/ami"),
    }
    write_json(eval_dir / "b5b-s42-step-32-run1-parity.json", {"parity": p42})
    base = unload_clean_b1(m42, base_frozen)

    # 2. Verify exposure-0 reload on b5b-s43 and run complete evaluation on b5b-s43-step-32.
    base_probe_logits = probe_logits(base, examples)
    rep43 = read_json(out / "b5b-s43.json")
    ckpt43_0 = out / "b5b-s43" / "step-0"
    verify_checkpoint(
        ckpt43_0,
        contract_for(payload, manifest, "open-video-stage-b1-b5b-s43", 43, examples, arm="B5b", arm_spec=b5b_spec, parent_step=None),
        0,
    )
    m43_0 = PeftModel.from_pretrained(base, ckpt43_0, is_trainable=False, local_files_only=True)
    m43_0.eval()
    if adapter_digest(m43_0) != rep43["checkpoint_snapshots"]["0"]["adapter_sha256"] or probe_logits(m43_0, examples) != base_probe_logits:
        raise ValueError("Exposure-zero reload equivalence failed on b5b-s43")
    base = unload_clean_b1(m43_0, base_frozen)

    ckpt43_32 = out / "b5b-s43" / "step-32"
    verify_checkpoint(
        ckpt43_32,
        contract_for(payload, manifest, "open-video-stage-b1-b5b-s43", 43, examples, arm="B5b", arm_spec=b5b_spec, parent_step=16),
        32,
    )
    print("Evaluating missing final state: b5b-s43-step-32 (all35_all_linear_r4)", flush=True)
    m43 = PeftModel.from_pretrained(base, ckpt43_32, is_trainable=False, local_files_only=True)
    m43.eval()
    res = evaluate_single_state(
        m43, tokenizer, probes_spec, protocol, food_ret, scitech_ret, heldout, held_examples,
        "b5b-s43-step-32", "B5b", 32,
    )
    write_json(eval_dir / "b5b-s43-step-32.json", res)
    base = unload_clean_b1(m43, base_frozen)

    write_json(out / "completed-recover.json", {
        "experiment": RECOVER_EXPERIMENT,
        "source_revision": os.environ["REELGPT_SOURCE_REVISION"],
        "foundation_sha256": base_frozen,
        "b5b_s42_run1_parity": p42,
        "b5b_s43_step0_matches_base_logits": True,
        "evaluated_state": "b5b-s43-step-32",
        "greedy_count": res["greedy_count"],
        "sampled_count": res["sampled_count"],
    })


def run(mode, model_dir, payload, output):
    torch.set_num_threads(2)
    training = mode == "train-recover"
    torch.use_deterministic_algorithms(training)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Worker GPU does not support native BF16")
    recover_manifest = read_json(payload / "recover-manifest.json")
    if recover_manifest.get("experiment") != RECOVER_EXPERIMENT:
        raise ValueError("Invalid recovery manifest")
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    manifest, examples, food_ret, scitech_ret, heldout, held_examples = validate_inputs(
        payload, processor.tokenizer, extra_entries=("recover-manifest.json",),
    )
    if verify_metadata(model_dir) != manifest["model_context"]:
        raise ValueError("Model context limit differs from manifest")
    attention = "eager" if training else manifest["protocol"]["evaluation"]["attention"]
    base, load_s = load_foundation(model_dir, attention)
    write_json(output / f"{mode}-load.json", {"load_s": load_s, "memory": memory(), "attention": attention})
    if mode == "train-recover":
        run_train_recover(base, payload, output, manifest, recover_manifest, examples)
    else:
        run_eval_recover(base, processor, payload, output, manifest, recover_manifest, examples, food_ret, scitech_ret, heldout, held_examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd")
    prep = sub.add_parser("prepare")
    prep.add_argument("--base-payload", type=Path, default=Path(".local/open-video/stage-b1-payload"))
    prep.add_argument("--run1-dir", type=Path, default=Path(".local/open-video/stage-b1-run"))
    prep.add_argument("--output", type=Path, default=Path(".local/open-video/stage-b1-recover-payload"))
    prep.add_argument("--skip-eval", action="store_true")

    if len(sys.argv) >= 2 and sys.argv[1] == "prepare":
        args = parser.parse_args()
        prepare_recovery_payload(args.base_payload, args.run1_dir, args.output, skip_eval=args.skip_eval)
        return

    wp = argparse.ArgumentParser(description=__doc__)
    for name in ("model_dir", "payload", "output"):
        wp.add_argument(name, type=Path)
    wp.add_argument("--mode", choices=MODES)
    args = wp.parse_args()
    if args.mode:
        run(**vars(args))
        return
    rec = read_json(args.payload / "recover-manifest.json")
    modes = ("train-recover",) if rec.get("skip_eval") else MODES
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")
    for mode in modes:
        print(f"Starting Stage B.1 recovery {mode}", flush=True)
        with (args.output / f"{mode}.log").open("w") as log:
            subprocess.run(
                [sys.executable, "-m", __spec__.name, str(args.model_dir), str(args.payload),
                 str(args.output), "--mode", mode],
                check=True, stdout=log, stderr=subprocess.STDOUT, env=env,
            )


if __name__ == "__main__":
    main()
