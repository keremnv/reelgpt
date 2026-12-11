"""Execute Open Video Stage A.2: 3-process recovery smoke, 6 fresh thematic runs, and 13-state evaluation."""

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys

import torch
from peft import PeftModel
from transformers import AutoProcessor, GenerationConfig

from experiments.gemma.e01.prepare import G1, verify_metadata
from experiments.gemma.e01.run import GemmaChatTokenizer
from experiments.gemma.validate import (
    adapter_digest, check_trainables, conversation, inject_adapter, json_digest, load_foundation,
    memory, negative_checks, probe_logits, read_json, save_state, snapshot, sync_time,
    verify_checkpoint,
)
from experiments.longitudinal.train_eval import resolve_eos_ids
from experiments.open_video.stage_a_run import score_nll_chunked, unload_clean
from experiments.open_video.stage_a2_prepare import PROBES, validate_inputs
from experiments.phase2.train_eval import generate_batch_phase2, make_optimizer
from reelgpt.gemma_loss import gemma_causal_loss
from reelgpt.run import digest, write_json
from reelgpt.train import frozen_digest

SMOKE = ("smoke-reference", "smoke-save", "smoke-resume")
MODES = ("smoke-reference", "smoke-save", "train-all", "evaluate")


def contract_for(payload, manifest, run_id, seed, examples, *, arm, parent_step=None):
    protocol = manifest["protocol"]
    return {
        "experiment": protocol["experiment"],
        "source_revision": os.environ["REELGPT_SOURCE_REVISION"],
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


def smoke_subset(encoded_arms, count=4):
    """Select the longest sequences across Arm A (food) and Arm B (scitech), covering all of Arm C too."""
    a_pool = [("A", i + 1, ex) for i, ex in enumerate(encoded_arms["A"])]
    b_pool = [("B", i + 1, ex) for i, ex in enumerate(encoded_arms["B"])]
    a_top = sorted(a_pool, key=lambda x: (-len(x[2]["input_ids"]), x[1]))[: count // 2]
    b_top = sorted(b_pool, key=lambda x: (-len(x[2]["input_ids"]), x[1]))[: count - len(a_top)]
    selected = sorted(a_top + b_top, key=lambda x: (x[0], x[1]))
    labels = [f"{arm}:{idx}" for arm, idx, _ in selected]
    examples = [ex for _, _, ex in selected]
    return labels, examples


def run_smoke_mode(base, mode, payload, out, manifest, encoded_arms):
    g1 = read_json(G1)
    protocol = manifest["protocol"]
    smoke_cfg = protocol["smoke"]
    seed = smoke_cfg["seed"]
    chunk_tokens = protocol["chunk_tokens"]
    labels, examples = smoke_subset(encoded_arms, smoke_cfg["windows"])
    total, cut = len(examples), smoke_cfg["cut"]
    binding = contract_for(payload, manifest, "smoke", seed, examples, arm="A_B_longest", parent_step=None)
    checkpoint = out / f"smoke-checkpoint-{cut}"
    resumed = mode == "smoke-resume"
    base_frozen = frozen_digest(base)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if resumed:
        verify_checkpoint(checkpoint, binding, cut)
        model = PeftModel.from_pretrained(base, checkpoint, is_trainable=True, local_files_only=True)
        targets = None
    else:
        model, targets = inject_adapter(base, g1["lora"], binding["model_revision"])
        if any(p.count_nonzero().item() for name, p in model.named_parameters() if ".lora_B." in name):
            raise ValueError("Initial smoke adapter contribution differs from zero")
    names = check_trainables(model, g1["lora"]["expected_trainable_parameters"])
    optimizer = make_optimizer(model, g1["training"]["learning_rate"])
    if resumed:
        optimizer.load_state_dict(torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True))
        rng = torch.load(checkpoint / "rng.pt", map_location="cpu", weights_only=True)
        torch.set_rng_state(rng["cpu"])
        torch.cuda.set_rng_state(rng["cuda"])

    initial = snapshot(model, optimizer, examples)
    peft_frozen = frozen_digest(model)
    start = cut if resumed else 0
    end = cut if mode == "smoke-save" else total
    midpoint = initial if resumed else None
    steps = []
    torch.cuda.reset_peak_memory_stats()
    for offset in range(start, end):
        model.train()
        example = examples[offset]
        tensors = {k: torch.tensor([example[k]], device="cuda") for k in ("input_ids", "labels")}
        started = sync_time()
        optimizer.zero_grad(set_to_none=True)
        loss = gemma_causal_loss(model, **tensors, chunk_tokens=chunk_tokens)
        loss.backward()
        optimizer.step()
        seconds = sync_time() - started
        nll = loss.item()
        if not math.isfinite(nll):
            raise ValueError(f"Non-finite smoke loss at step {offset + 1}")
        steps.append({
            "step": offset + 1,
            "source_label": labels[offset],
            "loss": nll,
            "sequence_tokens": len(example["input_ids"]),
            "tokens": example["supervised_tokens"],
            "update_s": seconds,
        })
        del loss, tensors
        if offset + 1 == cut:
            midpoint = snapshot(model, optimizer, examples)

    training_memory = memory()
    if peft_frozen != frozen_digest(model):
        raise ValueError("Frozen foundation parameters changed during smoke")
    if mode == "smoke-save":
        save_state(model, optimizer, checkpoint, binding, cut)
    final_snap = snapshot(model, optimizer, examples)
    del optimizer
    unloaded = unload_clean(model)
    if frozen_digest(unloaded) != base_frozen:
        raise ValueError("Foundation digest changed after smoke unload")
    write_json(out / f"{mode}.json", {
        "contract": binding,
        "pid": os.getpid(),
        "trainable_names": names,
        "targets": targets,
        "selected_labels": labels,
        "foundation_sha256": base_frozen,
        "peft_frozen_sha256": peft_frozen,
        "initial": initial,
        "midpoint": midpoint,
        "final": final_snap,
        "memory": training_memory,
        "steps": steps,
    })
    return unloaded, base_frozen


def verify_smoke(out, protocol):
    ref, saved, resumed = (read_json(out / f"{mode}.json") for mode in SMOKE)
    cut = protocol["smoke"]["cut"]
    total = protocol["smoke"]["windows"]
    limit = protocol["smoke"]["peak_reserved_limit_gib"] * 1024**3

    def points(row):
        return [(p["step"], p["source_label"], p["loss"], p["tokens"]) for p in row["steps"]]

    checkpoint = out / f"smoke-checkpoint-{cut}"
    checks = {
        "distinct_processes": len({r["pid"] for r in (ref, saved, resumed)}) == 3,
        "foundation_same": len({r["foundation_sha256"] for r in (ref, saved, resumed)}) == 1,
        "prefix_exact": (
            ref["initial"] == saved["initial"]
            and ref["midpoint"] == saved["final"]
            and points(ref)[:cut] == points(saved)
        ),
        "resume_exact": (
            resumed["initial"] == saved["final"]
            and resumed["final"] == ref["final"]
            and points(resumed) == points(ref)[cut:]
        ),
        "adamw_slots_and_step_cut": (
            resumed["initial"]["optimizer"]["steps"] == [cut]
            and resumed["initial"]["optimizer"]["slots"] == len(resumed["trainable_names"])
        ),
        "adamw_slots_and_step_end": (
            resumed["final"]["optimizer"]["steps"] == [total]
            and resumed["final"]["optimizer"]["slots"] == len(resumed["trainable_names"])
        ),
        "adapter_changed": ref["initial"]["adapter_sha256"] != ref["final"]["adapter_sha256"],
        "longest_window_memory_passed": all(r["memory"]["gpu_peak_reserved_bytes"] <= limit for r in (ref, saved, resumed)),
    }
    checks.update(negative_checks(checkpoint, saved["contract"], cut))
    try:
        verify_checkpoint(checkpoint, {**saved["contract"], "loss_path": "other"}, cut)
    except ValueError:
        checks["different_loss_path_rejected"] = True
    else:
        checks["different_loss_path_rejected"] = False
    write_json(out / "smoke-verification.json", {"checks": checks, "passed": all(checks.values())})
    if not all(checks.values()):
        raise ValueError(f"Stage A.2 recovery smoke gate failed: {checks}")


def run_fresh_arm(base, base_frozen, payload, out, manifest, arm, seed, examples):
    """Train one fresh independent trajectory from frozen foundation across exposures 1..N."""
    g1 = read_json(G1)
    protocol = manifest["protocol"]
    chunk_tokens = protocol["chunk_tokens"]
    run_id = f"arm-{arm.lower()}-s{seed}"
    canonical_id = f"open-video-stage-a2-{run_id}"
    print(f"Training {run_id} ({protocol['arms'][arm]}, {len(examples)} exposures, chunk_tokens={chunk_tokens})", flush=True)

    base_logits = probe_logits(base, examples)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, targets = inject_adapter(base, g1["lora"], manifest["foundation"]["revision"])
    if any(p.count_nonzero().item() for name, p in model.named_parameters() if ".lora_B." in name):
        raise ValueError(f"Initial adapter contribution differs from zero: {run_id}")
    names = check_trainables(model, g1["lora"]["expected_trainable_parameters"])
    optimizer = make_optimizer(model, g1["training"]["learning_rate"])
    if optimizer.state:
        raise ValueError(f"Fresh optimizer unexpectedly non-empty: {run_id}")

    initial = snapshot(model, optimizer, examples)
    if initial["probe_logits_sha256"] != base_logits:
        raise ValueError(f"Exposure-zero adapter logits differ from frozen foundation: {run_id}")
    peft_frozen = frozen_digest(model)

    arm_dir = out / run_id
    arm_dir.mkdir()
    c0 = contract_for(payload, manifest, canonical_id, seed, examples, arm=arm, parent_step=None)
    save_state(model, optimizer, arm_dir / "step-0", c0, 0)
    parent_step = 0
    checkpoint_digests = {"0": digest(arm_dir / "step-0" / "manifest.json")}
    checkpoint_snaps = {"0": initial}

    steps = []
    exposure_order = manifest["arms"][arm]["exposure_order"]
    torch.cuda.reset_peak_memory_stats()
    for ordinal, example in enumerate(examples, 1):
        model.train()
        tensors = {k: torch.tensor([example[k]], device="cuda") for k in ("input_ids", "labels")}
        started = sync_time()
        optimizer.zero_grad(set_to_none=True)
        loss = gemma_causal_loss(model, **tensors, chunk_tokens=chunk_tokens)
        loss.backward()
        optimizer.step()
        seconds = sync_time() - started
        nll = loss.item()
        if not math.isfinite(nll):
            raise ValueError(f"Non-finite training loss in {run_id} at exposure {ordinal}")
        steps.append({
            "step": ordinal,
            "experience_id": exposure_order[ordinal - 1],
            "loss": nll,
            "sequence_tokens": len(example["input_ids"]),
            "supervised_tokens": example["supervised_tokens"],
            "update_s": seconds,
        })
        del loss, tensors
        if ordinal in protocol["checkpoints"]:
            ckpt_contract = contract_for(payload, manifest, canonical_id, seed, examples, arm=arm, parent_step=parent_step)
            save_state(model, optimizer, arm_dir / f"step-{ordinal}", ckpt_contract, ordinal)
            checkpoint_digests[str(ordinal)] = digest(arm_dir / f"step-{ordinal}" / "manifest.json")
            checkpoint_snaps[str(ordinal)] = snapshot(model, optimizer, examples)
            parent_step = ordinal
            write_json(arm_dir / "progress.json", {"steps": steps, "memory": memory()})

    training_memory = memory()
    if frozen_digest(model) != peft_frozen:
        raise ValueError(f"Frozen foundation changed during {run_id}")
    expected_tok = protocol["expected_supervised_tokens"][arm][f"cp_{len(examples)}"]
    if len(steps) != len(examples) or sum(s["supervised_tokens"] for s in steps) != expected_tok:
        raise ValueError(f"Actual step/token count mismatch in {run_id}")

    del optimizer
    unloaded = unload_clean(model)
    if frozen_digest(unloaded) != base_frozen:
        raise ValueError(f"Foundation digest changed after unloading {run_id}")

    write_json(out / f"{run_id}.json", {
        "run_id": run_id,
        "canonical_id": canonical_id,
        "arm": arm,
        "condition": protocol["arms"][arm],
        "seed": seed,
        "pid": os.getpid(),
        "loss_path": protocol["loss"],
        "chunk_tokens": chunk_tokens,
        "trainable_names": names,
        "targets": targets,
        "foundation_sha256": base_frozen,
        "peft_frozen_sha256": peft_frozen,
        "exposure_zero_matches_base_logits": True,
        "checkpoint_snapshots": checkpoint_snaps,
        "checkpoint_manifest_digests": checkpoint_digests,
        "memory": training_memory,
        "total_update_s": sum(s["update_s"] for s in steps),
        "total_supervised_tokens": sum(s["supervised_tokens"] for s in steps),
        "steps": steps,
    })
    return unloaded


@torch.inference_mode()
def evaluate_single_state(
    model, tokenizer, probes_spec, protocol, food_ret, scitech_ret, heldout, held_examples, state_id, arm, ordinal,
):
    model.eval()
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError(f"Unfrozen parameter detected during evaluation of {state_id}")

    eval_cfg = protocol["evaluation"]
    decoding = probes_spec["decoding"]
    system_message = probes_spec["system_message"]
    batch_size = eval_cfg["batch_size"]
    max_new_tokens = eval_cfg["max_new_tokens"]
    eos_ids = resolve_eos_ids(model, tokenizer)
    eos_cfg = model.generation_config.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    greedy_cfg = GenerationConfig(
        max_new_tokens=max_new_tokens, do_sample=False,
        eos_token_id=eos_cfg, pad_token_id=pad_id,
    )
    sp = decoding["sampled"]
    sampled_cfg = GenerationConfig(
        max_new_tokens=max_new_tokens, do_sample=True,
        temperature=sp["temperature"], top_p=sp["top_p"], top_k=sp["top_k"],
        eos_token_id=eos_cfg, pad_token_id=pad_id,
    )

    by_id = {}
    sampled_rows = []
    for gname, rows in probes_spec["prompts"].items():
        for row in rows:
            entry = {"group": gname, **row}
            by_id[row["id"]] = entry
            if row.get("sample"):
                sampled_rows.append(entry)

    greedy_order = eval_cfg["greedy_batch_order"]
    greedy_prompts = [by_id[pid]["prompt"] for pid in greedy_order]
    sampled_prompts = [row["prompt"] for row in sampled_rows]

    torch.cuda.reset_peak_memory_stats()
    started = sync_time()
    greedy_raw = generate_batch_phase2(
        model, tokenizer, greedy_prompts,
        system_message=system_message, is_chat_model=True,
        generation_config=greedy_cfg, eos_ids=eos_ids,
        device=torch.device("cuda"), batch_size=batch_size, preserve_raw=True,
    )
    greedy_done = sync_time()
    sampled_raw = generate_batch_phase2(
        model, tokenizer, sampled_prompts,
        system_message=system_message, is_chat_model=True,
        generation_config=sampled_cfg, eos_ids=eos_ids,
        device=torch.device("cuda"), batch_size=batch_size,
        sample_seed=int(sp["seed"]), preserve_raw=True,
    )
    sampled_done = sync_time()

    greedy_out = [
        {
            **by_id[pid],
            "cap_hit": not res["eos_terminated"] and res["reply_tokens"] == max_new_tokens,
            **res,
        }
        for pid, res in zip(greedy_order, greedy_raw, strict=True)
    ]
    sampled_out = [
        {
            **row,
            "cap_hit": not res["eos_terminated"] and res["reply_tokens"] == max_new_tokens,
            **res,
        }
        for row, res in zip(sampled_rows, sampled_raw, strict=True)
    ]

    chunk_tokens = protocol["chunk_tokens"]

    def score_list(plist):
        out_rows = []
        for probe in plist:
            scores = score_nll_chunked(model, probe["example"], probe["prefix_tokens"], chunk_tokens)
            if arm == probe["niche_arm"]:
                seen = probe["niche_ordinal"] <= ordinal
            elif arm == "C":
                seen = probe["arm_c_ordinal"] is not None and probe["arm_c_ordinal"] <= ordinal
            else:
                seen = False
            out_rows.append({
                "probe_id": probe["probe_id"],
                "theme": probe["theme"],
                "niche_arm": probe["niche_arm"],
                "experience_id": probe["experience_id"],
                "niche_ordinal": probe["niche_ordinal"],
                "niche_half": probe["niche_half"],
                "in_arm_c": probe["in_arm_c"],
                "arm_c_ordinal": probe["arm_c_ordinal"],
                "arm_c_half": probe["arm_c_half"],
                "channel": probe["channel"],
                "under_8_tokens": probe["under_8_tokens"],
                "seen": seen,
                "prefix_tokens": probe["prefix_tokens"],
                **scores,
            })
        return out_rows

    food_scores = score_list(food_ret)
    scitech_scores = score_list(scitech_ret)
    ami_scores = [
        {"experience_id": row["experience_id"], **score_nll_chunked(model, ex, 16, chunk_tokens)}
        for row, ex in zip(heldout, held_examples, strict=True)
    ]
    nll_done = sync_time()

    return {
        "state_id": state_id,
        "arm": arm,
        "exposure": ordinal,
        "greedy_count": len(greedy_out),
        "sampled_count": len(sampled_out),
        "timing_s": {
            "greedy": greedy_done - started,
            "sampled": sampled_done - greedy_done,
            "nll": nll_done - sampled_done,
            "total": nll_done - started,
        },
        "memory": memory(),
        "greedy": greedy_out,
        "sampled": sampled_out,
        "food_retention_nll": food_scores,
        "scitech_retention_nll": scitech_scores,
        "ami_heldout_nll": ami_scores,
    }


def run_evaluate(base, processor, payload, out, manifest, encoded_arms, food_ret, scitech_ret, heldout, held_examples):
    probes_spec = read_json(PROBES)
    protocol = manifest["protocol"]
    tokenizer = GemmaChatTokenizer(processor.tokenizer)
    system_message = probes_spec["system_message"]

    # Verify GemmaChatTokenizer parity against official AutoProcessor chat template on all 44 prompts.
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

    max_context_needed = max(prompt_sizes) + protocol["evaluation"]["max_new_tokens"]
    if max_context_needed > manifest["model_context"]:
        raise ValueError("Evaluation prompt + max_new_tokens exceeds Gemma context limit")

    base_frozen = frozen_digest(base)
    eval_dir = out / "evaluation"
    eval_dir.mkdir()
    write_json(eval_dir / "template-check.json", {
        "prompts_checked": len(prompt_sizes),
        "max_prompt_tokens": max(prompt_sizes),
        "max_context_needed": max_context_needed,
        "foundation_sha256": base_frozen,
    })

    expected_states = protocol["evaluation"]["expected_total_states"]
    states_completed = []
    print(f"Evaluating state 1/{expected_states}: base", flush=True)
    base_res = evaluate_single_state(
        base, tokenizer, probes_spec, protocol, food_ret, scitech_ret, heldout, held_examples, "base", "base", 0,
    )
    write_json(eval_dir / "base.json", base_res)
    states_completed.append("base")

    base_probe_logits = {arm: probe_logits(base, encoded_arms[arm]) for arm in ("A", "B", "C")}
    exposure_zero_checks = {}

    state_idx = 1
    for arm in ("A", "B", "C"):
        examples = encoded_arms[arm]
        for seed in protocol["seeds"]:
            run_id = f"arm-{arm.lower()}-s{seed}"
            canonical_id = f"open-video-stage-a2-{run_id}"
            run_report = read_json(out / f"{run_id}.json")
            parent_step = None
            for ordinal in [0, *protocol["checkpoints"]]:
                ckpt = out / run_id / f"step-{ordinal}"
                binding = contract_for(payload, manifest, canonical_id, seed, examples, arm=arm, parent_step=parent_step)
                verify_checkpoint(ckpt, binding, ordinal)
                state = torch.load(ckpt / "optimizer.pt", map_location="cpu", weights_only=True)["state"]
                steps_seen = {int(v["step"].item()) for v in state.values()}
                if (ordinal and (steps_seen != {ordinal} or len(state) != 16)) or (not ordinal and state):
                    raise ValueError(f"AdamW state mismatch on {run_id} step-{ordinal}")
                parent_step = ordinal

                model = PeftModel.from_pretrained(base, ckpt, is_trainable=False, local_files_only=True)
                model.eval()
                if ordinal == 0:
                    reloaded_digest = adapter_digest(model)
                    reloaded_logits = probe_logits(model, examples)
                    if reloaded_digest != run_report["checkpoint_snapshots"]["0"]["adapter_sha256"] or reloaded_logits != base_probe_logits[arm]:
                        raise ValueError(f"Exposure-zero reload equivalence failed: {run_id}")
                    exposure_zero_checks[run_id] = {
                        "adapter_sha256": reloaded_digest,
                        "matches_base_logits": True,
                        "optimizer_slots": 0,
                    }
                    print(f"Verified exposure-0 checkpoint: {run_id}", flush=True)
                else:
                    state_idx += 1
                    state_id = f"{run_id}-step-{ordinal}"
                    print(f"Evaluating state {state_idx}/{expected_states}: {state_id}", flush=True)
                    res = evaluate_single_state(
                        model, tokenizer, probes_spec, protocol, food_ret, scitech_ret, heldout, held_examples,
                        state_id, arm, ordinal,
                    )
                    write_json(eval_dir / f"{state_id}.json", res)
                    states_completed.append(state_id)
                base = unload_clean(model)
                if frozen_digest(base) != base_frozen:
                    raise ValueError(f"Foundation digest changed after evaluating {run_id} step-{ordinal}")

    total_gens = sum(
        read_json(eval_dir / f"{sid}.json")["greedy_count"] + read_json(eval_dir / f"{sid}.json")["sampled_count"]
        for sid in states_completed
    )
    if len(states_completed) != expected_states or total_gens != protocol["evaluation"]["expected_total_generations"]:
        raise ValueError(f"Incomplete evaluation: states={len(states_completed)}, gens={total_gens}")
    write_json(out / "completed.json", {
        "experiment": protocol["experiment"],
        "source_revision": os.environ["REELGPT_SOURCE_REVISION"],
        "manifest_sha256": digest(payload / "manifest.json"),
        "foundation_sha256": base_frozen,
        "exposure_zero_checks": exposure_zero_checks,
        "states_completed": states_completed,
        "total_generations": total_gens,
    })


def run(mode, model_dir, payload, output):
    torch.set_num_threads(2)
    training = mode != "evaluate"
    torch.use_deterministic_algorithms(training)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Worker GPU does not support native BF16")
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    manifest, encoded_arms, food_ret, scitech_ret, heldout, held_examples = validate_inputs(payload, processor.tokenizer)
    if verify_metadata(model_dir) != manifest["model_context"]:
        raise ValueError("Model context limit differs from manifest")
    attention = "eager" if training else manifest["protocol"]["evaluation"]["attention"]
    base, load_s = load_foundation(model_dir, attention)
    write_json(output / f"{mode}-load.json", {"load_s": load_s, "memory": memory(), "attention": attention})

    if mode in ("smoke-reference", "smoke-save"):
        run_smoke_mode(base, mode, payload, output, manifest, encoded_arms)
    elif mode == "train-all":
        base, base_frozen = run_smoke_mode(base, "smoke-resume", payload, output, manifest, encoded_arms)
        verify_smoke(output, manifest["protocol"])
        for arm in ("A", "B", "C"):
            for seed in manifest["protocol"]["seeds"]:
                base = run_fresh_arm(base, base_frozen, payload, output, manifest, arm, seed, encoded_arms[arm])
    else:
        run_evaluate(base, processor, payload, output, manifest, encoded_arms, food_ret, scitech_ret, heldout, held_examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model_dir", "payload", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    if args.mode:
        run(**vars(args))
        return
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")
    for mode in MODES:
        print(f"Starting Stage A.2 {mode}", flush=True)
        with (args.output / f"{mode}.log").open("w") as log:
            subprocess.run(
                [sys.executable, "-m", __spec__.name, str(args.model_dir), str(args.payload),
                 str(args.output), "--mode", mode],
                check=True, stdout=log, stderr=subprocess.STDOUT, env=env,
            )


if __name__ == "__main__":
    main()
