"""Execute Open Video Stage A.1: Stage A step-19 continuation smoke, 4 trajectories, and 13-state evaluation."""

import argparse
import gc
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
from experiments.open_video.stage_a_prepare import PROBES
from experiments.open_video.stage_a_run import score_nll_chunked, unload_clean
from experiments.open_video.stage_a1_prepare import PROTOCOL, validate_inputs
from experiments.phase2.train_eval import generate_batch_phase2, make_optimizer
from reelgpt.gemma_loss import gemma_causal_loss
from reelgpt.run import digest, write_json
from reelgpt.train import frozen_digest

SMOKE = ("smoke-reference", "smoke-save", "smoke-resume")
MODES = ("smoke-reference", "smoke-save", "train-all", "evaluate")


def stage_a_parent_contract(manifest, seed):
    parent = manifest["stage_a_parent"]
    protocol = manifest["protocol"]
    return {
        "experiment": parent["parent_experiment"],
        "source_revision": parent["parent_source_revision"],
        "manifest_sha256": parent["parent_manifest_sha256"],
        "model_revision": manifest["foundation"]["revision"],
        "dtype": "bfloat16",
        "attention": "eager",
        "loss_path": protocol["loss"],
        "chunk_tokens": protocol["chunk_tokens"],
        "arm": "A",
        "seed": seed,
        "run_id": f"open-video-stage-a-arm-a-s{seed}",
        "parent_step": parent["parent_checkpoint_parent_step"],
        "tokens_sha256": parent["parent_arm_a_tokens_sha256"],
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "deterministic": True,
        "tf32": False,
        "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    }


def contract_for(payload, manifest, run_id, seed, examples, *, arm, parent_step=None, parent_lineage=None):
    protocol = manifest["protocol"]
    binding = {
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
    if parent_lineage is not None:
        binding["parent_lineage"] = parent_lineage
    return binding


def load_verified_stage_a_parent(base, payload, manifest, seed, prefix_examples, *, trainable=True):
    """Fail-closed verification and load of Stage A arm-a-s{seed}/step-19 checkpoint."""
    g1 = read_json(G1)
    sa_run_id = f"arm-a-s{seed}"
    ckpt = payload / "parent_checkpoints" / sa_run_id / "step-19"
    report = read_json(payload / "parent_checkpoints" / f"{sa_run_id}.json")
    expected_ckpt_sha = manifest["stage_a_parent"]["parent_checkpoint_manifest_digests"][sa_run_id]
    if digest(ckpt / "manifest.json") != expected_ckpt_sha:
        raise ValueError(f"Parent Stage A checkpoint manifest digest mismatch: {sa_run_id}")

    parent_binding = stage_a_parent_contract(manifest, seed)
    verify_checkpoint(ckpt, parent_binding, 19)

    model = PeftModel.from_pretrained(base, ckpt, is_trainable=trainable, local_files_only=True)
    if not trainable:
        model.eval()
        reloaded_adapter = adapter_digest(model)
        if reloaded_adapter != report["final_19"]["adapter_sha256"]:
            raise ValueError(f"Stage A parent inference reload adapter mismatch on {sa_run_id}")
        return model, None, None, report

    names = check_trainables(model, g1["lora"]["expected_trainable_parameters"])
    optimizer = make_optimizer(model, g1["training"]["learning_rate"])
    optimizer.load_state_dict(torch.load(ckpt / "optimizer.pt", map_location="cpu", weights_only=True))
    rng = torch.load(ckpt / "rng.pt", map_location="cpu", weights_only=True)
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state(rng["cuda"])

    snap = snapshot(model, optimizer, prefix_examples)
    if snap != report["final_19"]:
        raise ValueError(
            f"Stage A parent continuation snapshot mismatch on {sa_run_id}: "
            f"got {snap} vs expected {report['final_19']}"
        )
    return model, optimizer, names, report


def continuation_smoke_subset(encoded_arms, count=4):
    """Select the longest new sequences across Arm V (steps 20..N) and Arm T (steps 1..N)."""
    pool = []
    for idx, ex in enumerate(encoded_arms["V"][19:], 20):
        pool.append(("V", idx, ex))
    for idx, ex in enumerate(encoded_arms["T"], 1):
        pool.append(("T", idx, ex))
    # Guarantee top-2 longest from V and top-2 longest from T (4 total) so both arms' peak memory is proven!
    v_top = sorted([p for p in pool if p[0] == "V"], key=lambda x: (-len(x[2]["input_ids"]), x[1]))[: count // 2]
    t_top = sorted([p for p in pool if p[0] == "T"], key=lambda x: (-len(x[2]["input_ids"]), x[1]))[: count - len(v_top)]
    selected = sorted(v_top + t_top, key=lambda x: (x[0], x[1]))
    labels = [f"{arm}:{idx}" for arm, idx, _ in selected]
    examples = [ex for _, _, ex in selected]
    return labels, examples


def run_smoke_mode(base, mode, payload, out, manifest, encoded_arms):
    """3-process continuation & recovery gate starting directly from verified Stage A arm-a-s42/step-19."""
    g1 = read_json(G1)
    protocol = manifest["protocol"]
    smoke_cfg = protocol["smoke"]
    seed = smoke_cfg["seed"]
    chunk_tokens = protocol["chunk_tokens"]
    prefix_examples = encoded_arms["V"][:19]
    labels, examples = continuation_smoke_subset(encoded_arms, smoke_cfg["windows"])
    base_step = 19
    cut_rel = smoke_cfg["cut"]
    cut_abs = base_step + cut_rel
    total_abs = base_step + len(examples)
    parent_lineage = {
        "parent_experiment": manifest["stage_a_parent"]["parent_experiment"],
        "parent_run_id": f"arm-a-s{seed}",
        "parent_step": 19,
        "parent_checkpoint_manifest_sha256": manifest["stage_a_parent"]["parent_checkpoint_manifest_digests"][f"arm-a-s{seed}"],
    }
    binding = contract_for(
        payload, manifest, "smoke-continuation", seed, examples,
        arm="V_T_longest", parent_step=19, parent_lineage=parent_lineage,
    )
    checkpoint = out / f"smoke-checkpoint-{cut_abs}"
    resumed = mode == "smoke-resume"
    base_frozen = frozen_digest(base)

    parent_snap_exact = False
    if resumed:
        verify_checkpoint(checkpoint, binding, cut_abs)
        model = PeftModel.from_pretrained(base, checkpoint, is_trainable=True, local_files_only=True)
        names = check_trainables(model, g1["lora"]["expected_trainable_parameters"])
        optimizer = make_optimizer(model, g1["training"]["learning_rate"])
        optimizer.load_state_dict(torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True))
        rng = torch.load(checkpoint / "rng.pt", map_location="cpu", weights_only=True)
        torch.set_rng_state(rng["cpu"])
        torch.cuda.set_rng_state(rng["cuda"])
    else:
        model, optimizer, names, _ = load_verified_stage_a_parent(
            base, payload, manifest, seed, prefix_examples, trainable=True,
        )
        parent_snap_exact = True

    initial = snapshot(model, optimizer, examples)
    peft_frozen = frozen_digest(model)
    start_rel = cut_rel if resumed else 0
    end_rel = cut_rel if mode == "smoke-save" else len(examples)
    midpoint = initial if resumed else None
    steps = []
    torch.cuda.reset_peak_memory_stats()
    for offset in range(start_rel, end_rel):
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
            raise ValueError(f"Non-finite smoke loss at step {base_step + offset + 1}")
        steps.append({
            "step": base_step + offset + 1,
            "source_label": labels[offset],
            "loss": nll,
            "sequence_tokens": len(example["input_ids"]),
            "tokens": example["supervised_tokens"],
            "update_s": seconds,
        })
        del loss, tensors
        if offset + 1 == cut_rel:
            midpoint = snapshot(model, optimizer, examples)

    training_memory = memory()
    if peft_frozen != frozen_digest(model):
        raise ValueError("Frozen foundation parameters changed during continuation smoke")
    if mode == "smoke-save":
        save_state(model, optimizer, checkpoint, binding, cut_abs)
    final_snap = snapshot(model, optimizer, examples)
    del optimizer
    unloaded = unload_clean(model)
    if frozen_digest(unloaded) != base_frozen:
        raise ValueError("Foundation digest changed after continuation smoke unload")
    write_json(out / f"{mode}.json", {
        "contract": binding,
        "pid": os.getpid(),
        "trainable_names": names,
        "foundation_sha256": base_frozen,
        "peft_frozen_sha256": peft_frozen,
        "parent_step19_exact_match": parent_snap_exact,
        "selected_labels": labels,
        "initial": initial,
        "midpoint": midpoint,
        "final": final_snap,
        "memory": training_memory,
        "steps": steps,
    })
    return unloaded, base_frozen


def verify_smoke(out, protocol):
    ref, saved, resumed = (read_json(out / f"{mode}.json") for mode in SMOKE)
    cut_rel = protocol["smoke"]["cut"]
    cut_abs = 19 + cut_rel
    end_abs = 19 + protocol["smoke"]["windows"]
    limit = protocol["smoke"]["peak_reserved_limit_gib"] * 1024**3

    def points(row):
        return [(p["step"], p["source_label"], p["loss"], p["tokens"]) for p in row["steps"]]

    checkpoint = out / f"smoke-checkpoint-{cut_abs}"
    checks = {
        "distinct_processes": len({r["pid"] for r in (ref, saved, resumed)}) == 3,
        "foundation_same": len({r["foundation_sha256"] for r in (ref, saved, resumed)}) == 1,
        "parent_step19_exact_match": bool(ref["parent_step19_exact_match"] and saved["parent_step19_exact_match"]),
        "prefix_exact": (
            ref["initial"] == saved["initial"]
            and ref["midpoint"] == saved["final"]
            and points(ref)[:cut_rel] == points(saved)
        ),
        "resume_exact": (
            resumed["initial"] == saved["final"]
            and resumed["final"] == ref["final"]
            and points(resumed) == points(ref)[cut_rel:]
        ),
        "adamw_slots_and_step_cut": (
            resumed["initial"]["optimizer"]["steps"] == [cut_abs]
            and resumed["initial"]["optimizer"]["slots"] == len(resumed["trainable_names"])
        ),
        "adamw_slots_and_step_end": (
            resumed["final"]["optimizer"]["steps"] == [end_abs]
            and resumed["final"]["optimizer"]["slots"] == len(resumed["trainable_names"])
        ),
        "adapter_changed": ref["initial"]["adapter_sha256"] != ref["final"]["adapter_sha256"],
        "longest_window_memory_passed": all(r["memory"]["gpu_peak_reserved_bytes"] <= limit for r in (ref, saved, resumed)),
    }
    checks.update(negative_checks(checkpoint, saved["contract"], cut_abs))
    try:
        verify_checkpoint(checkpoint, {**saved["contract"], "loss_path": "other"}, cut_abs)
    except ValueError:
        checks["different_loss_path_rejected"] = True
    else:
        checks["different_loss_path_rejected"] = False
    write_json(out / "smoke-verification.json", {"checks": checks, "passed": all(checks.values())})
    if not all(checks.values()):
        raise ValueError(f"Stage A.1 continuation smoke gate failed: {checks}")


def run_arm_v_continuation(base, base_frozen, payload, out, manifest, seed, examples):
    """Continue Arm V directly from verified Stage A arm-a-s{seed}/step-19 across exposures 20..N."""
    protocol = manifest["protocol"]
    chunk_tokens = protocol["chunk_tokens"]
    run_id = f"arm-v-s{seed}"
    canonical_id = f"open-video-stage-a1-{run_id}"
    prefix_examples = examples[:19]
    print(f"Continuing {run_id} from Stage A step-19 ({len(examples) - 19} new exposures, chunk_tokens={chunk_tokens})", flush=True)

    model, optimizer, names, sa_report = load_verified_stage_a_parent(
        base, payload, manifest, seed, prefix_examples, trainable=True,
    )
    peft_frozen = frozen_digest(model)
    initial_19 = snapshot(model, optimizer, prefix_examples)

    arm_dir = out / run_id
    arm_dir.mkdir()
    parent_lineage = {
        "parent_experiment": manifest["stage_a_parent"]["parent_experiment"],
        "parent_run_id": f"arm-a-s{seed}",
        "parent_step": 19,
        "parent_checkpoint_manifest_sha256": manifest["stage_a_parent"]["parent_checkpoint_manifest_digests"][f"arm-a-s{seed}"],
    }
    parent_step = 19
    checkpoint_digests = {"19_parent": parent_lineage["parent_checkpoint_manifest_sha256"]}
    checkpoint_snaps = {"19_parent": initial_19}

    steps = []
    exposure_order = manifest["arms"]["V"]["exposure_order"]
    torch.cuda.reset_peak_memory_stats()
    for ordinal in range(20, len(examples) + 1):
        example = examples[ordinal - 1]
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
            ckpt_contract = contract_for(
                payload, manifest, canonical_id, seed, examples,
                arm="V", parent_step=parent_step, parent_lineage=parent_lineage,
            )
            save_state(model, optimizer, arm_dir / f"step-{ordinal}", ckpt_contract, ordinal)
            checkpoint_digests[str(ordinal)] = digest(arm_dir / f"step-{ordinal}" / "manifest.json")
            checkpoint_snaps[str(ordinal)] = snapshot(model, optimizer, prefix_examples)
            parent_step = ordinal
            write_json(arm_dir / "progress.json", {"steps": steps, "memory": memory()})

    training_memory = memory()
    if frozen_digest(model) != peft_frozen:
        raise ValueError(f"Frozen foundation changed during {run_id}")
    expected_new_tok = (
        protocol["expected_supervised_tokens"]["V"][f"cp_{len(examples)}"]
        - protocol["expected_supervised_tokens"]["V"]["cp_19"]
    )
    if len(steps) != len(examples) - 19 or sum(s["supervised_tokens"] for s in steps) != expected_new_tok:
        raise ValueError(f"Actual continuation step/token count mismatch in {run_id}")

    del optimizer
    unloaded = unload_clean(model)
    if frozen_digest(unloaded) != base_frozen:
        raise ValueError(f"Foundation digest changed after unloading {run_id}")

    write_json(out / f"{run_id}.json", {
        "run_id": run_id,
        "canonical_id": canonical_id,
        "arm": "V",
        "seed": seed,
        "pid": os.getpid(),
        "continued_from_stage_a": True,
        "parent_lineage": parent_lineage,
        "parent_step19_snapshot_exact": True,
        "loss_path": protocol["loss"],
        "chunk_tokens": chunk_tokens,
        "trainable_names": names,
        "foundation_sha256": base_frozen,
        "peft_frozen_sha256": peft_frozen,
        "checkpoint_snapshots": checkpoint_snaps,
        "checkpoint_manifest_digests": checkpoint_digests,
        "memory": training_memory,
        "total_update_s_new": sum(s["update_s"] for s in steps),
        "new_supervised_tokens": sum(s["supervised_tokens"] for s in steps),
        "cumulative_supervised_tokens": protocol["expected_supervised_tokens"]["V"][f"cp_{len(examples)}"],
        "steps": steps,
    })
    return unloaded


def run_arm_t_fresh(base, base_frozen, payload, out, manifest, seed, examples):
    """Train Arm T (matched non-video control) from frozen foundation with fresh LoRA + AdamW."""
    g1 = read_json(G1)
    protocol = manifest["protocol"]
    chunk_tokens = protocol["chunk_tokens"]
    run_id = f"arm-t-s{seed}"
    canonical_id = f"open-video-stage-a1-{run_id}"
    print(f"Training {run_id} fresh ({len(examples)} exposures, chunk_tokens={chunk_tokens})", flush=True)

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
    c0 = contract_for(payload, manifest, canonical_id, seed, examples, arm="T", parent_step=None)
    save_state(model, optimizer, arm_dir / "step-0", c0, 0)
    parent_step = 0
    checkpoint_digests = {"0": digest(arm_dir / "step-0" / "manifest.json")}
    checkpoint_snaps = {"0": initial}

    steps = []
    exposure_order = manifest["arms"]["T"]["exposure_order"]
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
            ckpt_contract = contract_for(payload, manifest, canonical_id, seed, examples, arm="T", parent_step=parent_step)
            save_state(model, optimizer, arm_dir / f"step-{ordinal}", ckpt_contract, ordinal)
            checkpoint_digests[str(ordinal)] = digest(arm_dir / f"step-{ordinal}" / "manifest.json")
            checkpoint_snaps[str(ordinal)] = snapshot(model, optimizer, examples)
            parent_step = ordinal
            write_json(arm_dir / "progress.json", {"steps": steps, "memory": memory()})

    training_memory = memory()
    if frozen_digest(model) != peft_frozen:
        raise ValueError(f"Frozen foundation changed during {run_id}")
    expected_tok = protocol["expected_supervised_tokens"]["T"][f"cp_{len(examples)}"]
    if len(steps) != len(examples) or sum(s["supervised_tokens"] for s in steps) != expected_tok:
        raise ValueError(f"Actual token/step count mismatch in {run_id}")

    del optimizer
    unloaded = unload_clean(model)
    if frozen_digest(unloaded) != base_frozen:
        raise ValueError(f"Foundation digest changed after unloading {run_id}")

    write_json(out / f"{run_id}.json", {
        "run_id": run_id,
        "canonical_id": canonical_id,
        "arm": "T",
        "seed": seed,
        "pid": os.getpid(),
        "continued_from_stage_a": False,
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
        "cumulative_supervised_tokens": sum(s["supervised_tokens"] for s in steps),
        "steps": steps,
    })
    return unloaded


@torch.inference_mode()
def score_all_nll(model, v_retention, c_retention, heldout, held_examples, ordinal, arm_tag, chunk_tokens):
    def score_list(probes, seen_flag):
        rows = []
        for probe in probes:
            sc = score_nll_chunked(model, probe["example"], probe["prefix_tokens"], chunk_tokens)
            rows.append({
                "probe_id": probe["probe_id"],
                "arm": probe["arm"],
                "experience_id": probe["experience_id"],
                "exposure_index": probe["exposure_index"],
                "segment": probe["segment"],
                "channel": probe["channel"],
                "under_8_tokens": probe["under_8_tokens"],
                "seen": bool(seen_flag and probe["exposure_index"] <= ordinal),
                "prefix_tokens": probe["prefix_tokens"],
                **sc,
            })
        return rows

    v_scores = score_list(v_retention, arm_tag == "V")
    c_scores = score_list(c_retention, arm_tag == "T")
    ami_scores = []
    for row, ex in zip(heldout, held_examples, strict=True):
        sc = score_nll_chunked(model, ex, 16, chunk_tokens)
        ami_scores.append({"experience_id": row["experience_id"], **sc})
    return v_scores, c_scores, ami_scores


@torch.inference_mode()
def evaluate_full_state(model, tokenizer, probes_spec, protocol, v_ret, c_ret, heldout, held_examples, state_id, ordinal, arm_tag):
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
        {**by_id[pid], "cap_hit": not res["eos_terminated"] and res["reply_tokens"] == max_new_tokens, **res}
        for pid, res in zip(greedy_order, greedy_raw, strict=True)
    ]
    sampled_out = [
        {**row, "cap_hit": not res["eos_terminated"] and res["reply_tokens"] == max_new_tokens, **res}
        for row, res in zip(sampled_rows, sampled_raw, strict=True)
    ]

    v_scores, c_scores, ami_scores = score_all_nll(
        model, v_ret, c_ret, heldout, held_examples, ordinal, arm_tag, protocol["chunk_tokens"],
    )
    nll_done = sync_time()

    return {
        "state_id": state_id,
        "arm": arm_tag,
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
        "video_retention_nll": v_scores,
        "control_retention_nll": c_scores,
        "ami_heldout_nll": ami_scores,
    }


def verify_stage_a_parity(state_id, v_scores, ami_scores, ref):
    ret19 = [r["nll_sum"] for r in v_scores[:19]]
    ami16 = [r["nll_sum"] for r in ami_scores]
    ret_diff = max(abs(a - b) for a, b in zip(ret19, ref["retention_19_nll_sums"], strict=True))
    ami_diff = max(abs(a - b) for a, b in zip(ami16, ref["ami_16_nll_sums"], strict=True))
    if ret_diff > 1e-2 or ami_diff > 1e-2:
        raise ValueError(f"Cross-worker Stage A parity failed on {state_id}: ret_diff={ret_diff}, ami_diff={ami_diff}")
    return {"max_abs_diff_ret19": ret_diff, "max_abs_diff_ami16": ami_diff, "exact_zero": ret_diff == 0.0 and ami_diff == 0.0}


def run_evaluate(base, processor, payload, out, manifest, encoded_arms, v_ret, c_ret, heldout, held_examples):
    probes_spec = read_json(PROBES)
    protocol = manifest["protocol"]
    tokenizer = GemmaChatTokenizer(processor.tokenizer)
    system_message = probes_spec["system_message"]
    chunk_tokens = protocol["chunk_tokens"]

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
    if base_frozen != manifest["stage_a_parent"]["parent_foundation_sha256"]:
        raise ValueError("Foundation SHA-256 differs from Stage A parent foundation_sha256")

    eval_dir = out / "evaluation"
    eval_dir.mkdir()
    write_json(eval_dir / "template-check.json", {
        "prompts_checked": len(prompt_sizes),
        "max_prompt_tokens": max(prompt_sizes),
        "max_context_needed": max_context_needed,
        "foundation_sha256": base_frozen,
        "matches_stage_a_foundation": True,
    })

    # 1. Cross-worker mathematical parity + expanded Stage A.1 NLL scoring on base and Arm V step-19 states.
    parity_checks = {}
    refs = manifest["stage_a_parent"]["parent_eval_nll_refs"]

    print("Scoring Stage A.1 NLL & verifying Stage A parity: base", flush=True)
    t0 = sync_time()
    v_sc, c_sc, ami_sc = score_all_nll(base, v_ret, c_ret, heldout, held_examples, 0, "base", chunk_tokens)
    parity_checks["base"] = verify_stage_a_parity("base", v_sc, ami_sc, refs["base"])
    write_json(eval_dir / "base-nll-parity.json", {
        "state_id": "base", "arm": "base", "exposure": 0, "generations_reused_from": "stage-a/evaluation/base.json",
        "parity": parity_checks["base"], "nll_s": sync_time() - t0,
        "video_retention_nll": v_sc, "control_retention_nll": c_sc, "ami_heldout_nll": ami_sc,
    })

    prefix_examples = encoded_arms["V"][:19]
    for seed in protocol["seeds"]:
        state_id = f"arm-v-s{seed}-step-19"
        print(f"Scoring Stage A.1 NLL & verifying Stage A parity: {state_id}", flush=True)
        model, _, _, _ = load_verified_stage_a_parent(base, payload, manifest, seed, prefix_examples, trainable=False)
        t0 = sync_time()
        v_sc, c_sc, ami_sc = score_all_nll(model, v_ret, c_ret, heldout, held_examples, 19, "V", chunk_tokens)
        parity_checks[state_id] = verify_stage_a_parity(state_id, v_sc, ami_sc, refs[state_id])
        write_json(eval_dir / f"{state_id}-nll-parity.json", {
            "state_id": state_id, "arm": "V", "exposure": 19,
            "generations_reused_from": f"stage-a/evaluation/arm-a-s{seed}-step-19.json",
            "parity": parity_checks[state_id], "nll_s": sync_time() - t0,
            "video_retention_nll": v_sc, "control_retention_nll": c_sc, "ami_heldout_nll": ami_sc,
        })
        base = unload_clean(model)
        if frozen_digest(base) != base_frozen:
            raise ValueError(f"Foundation digest changed after unloading {state_id}")

    # 2. Verify exposure-zero checkpoints for Arm T and evaluate all 10 new states!
    base_t_logits = probe_logits(base, encoded_arms["T"])
    exposure_zero_checks = {}
    new_states_completed = []
    state_idx = 0
    total_new_states = protocol["evaluation"]["expected_new_states"]

    for arm in ("V", "T"):
        examples = encoded_arms[arm]
        for seed in protocol["seeds"]:
            run_id = f"arm-{arm.lower()}-s{seed}"
            canonical_id = f"open-video-stage-a1-{run_id}"
            run_report = read_json(out / f"{run_id}.json")

            if arm == "T":
                ckpt0 = out / run_id / "step-0"
                c0 = contract_for(payload, manifest, canonical_id, seed, examples, arm="T", parent_step=None)
                verify_checkpoint(ckpt0, c0, 0)
                st0 = torch.load(ckpt0 / "optimizer.pt", map_location="cpu", weights_only=True)["state"]
                if st0:
                    raise ValueError(f"Non-empty optimizer on {run_id} step-0")
                m0 = PeftModel.from_pretrained(base, ckpt0, is_trainable=False, local_files_only=True)
                m0.eval()
                reloaded_digest = adapter_digest(m0)
                reloaded_logits = probe_logits(m0, examples)
                if reloaded_digest != run_report["checkpoint_snapshots"]["0"]["adapter_sha256"] or reloaded_logits != base_t_logits:
                    raise ValueError(f"Exposure-zero reload equivalence failed: {run_id}")
                exposure_zero_checks[run_id] = {
                    "adapter_sha256": reloaded_digest, "matches_base_logits": True, "optimizer_slots": 0,
                }
                base = unload_clean(m0)
                if frozen_digest(base) != base_frozen:
                    raise ValueError(f"Foundation digest changed after {run_id} step-0")
                parent_step = 0
                eval_checkpoints = list(protocol["checkpoints"])
                parent_lineage = None
            else:
                parent_step = 19
                eval_checkpoints = [cp for cp in protocol["checkpoints"] if cp > 19]
                parent_lineage = run_report["parent_lineage"]

            for ordinal in eval_checkpoints:
                ckpt = out / run_id / f"step-{ordinal}"
                binding = contract_for(
                    payload, manifest, canonical_id, seed, examples,
                    arm=arm, parent_step=parent_step, parent_lineage=parent_lineage,
                )
                verify_checkpoint(ckpt, binding, ordinal)
                opt_state = torch.load(ckpt / "optimizer.pt", map_location="cpu", weights_only=True)["state"]
                steps_seen = {int(v["step"].item()) for v in opt_state.values()}
                if steps_seen != {ordinal} or len(opt_state) != 16:
                    raise ValueError(f"AdamW state mismatch on {run_id} step-{ordinal}: slots={len(opt_state)}, steps={steps_seen}")
                parent_step = ordinal

                state_idx += 1
                state_id = f"{run_id}-step-{ordinal}"
                print(f"Evaluating new state {state_idx}/{total_new_states}: {state_id}", flush=True)
                model = PeftModel.from_pretrained(base, ckpt, is_trainable=False, local_files_only=True)
                model.eval()
                res = evaluate_full_state(
                    model, tokenizer, probes_spec, protocol, v_ret, c_ret, heldout, held_examples,
                    state_id, ordinal, arm,
                )
                write_json(eval_dir / f"{state_id}.json", res)
                new_states_completed.append(state_id)
                base = unload_clean(model)
                if frozen_digest(base) != base_frozen:
                    raise ValueError(f"Foundation digest changed after evaluating {state_id}")

    new_gens = sum(
        read_json(eval_dir / f"{sid}.json")["greedy_count"] + read_json(eval_dir / f"{sid}.json")["sampled_count"]
        for sid in new_states_completed
    )
    if len(new_states_completed) != total_new_states or new_gens != protocol["evaluation"]["expected_new_generations"]:
        raise ValueError(f"Incomplete evaluation: states={len(new_states_completed)}, gens={new_gens}")

    write_json(out / "completed.json", {
        "experiment": protocol["experiment"],
        "source_revision": os.environ["REELGPT_SOURCE_REVISION"],
        "manifest_sha256": digest(payload / "manifest.json"),
        "foundation_sha256": base_frozen,
        "stage_a_parity_checks": parity_checks,
        "exposure_zero_checks": exposure_zero_checks,
        "reused_verified_stage_a_states": ["base", "arm-v-s42-step-19", "arm-v-s43-step-19"],
        "new_states_completed": new_states_completed,
        "new_generations": new_gens,
        "total_combined_states": 3 + len(new_states_completed),
        "total_combined_generations": 3 * 65 + new_gens,
    })


def run(mode, model_dir, payload, output):
    torch.set_num_threads(2)
    training = mode != "evaluate"
    torch.use_deterministic_algorithms(training)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Worker GPU does not support native BF16")
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    manifest, encoded_arms, v_ret, c_ret, heldout, held_examples = validate_inputs(payload, processor.tokenizer)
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
        for seed in manifest["protocol"]["seeds"]:
            base = run_arm_v_continuation(base, base_frozen, payload, output, manifest, seed, encoded_arms["V"])
        for seed in manifest["protocol"]["seeds"]:
            base = run_arm_t_fresh(base, base_frozen, payload, output, manifest, seed, encoded_arms["T"])
    else:
        run_evaluate(base, processor, payload, output, manifest, encoded_arms, v_ret, c_ret, heldout, held_examples)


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
        print(f"Starting Stage A.1 {mode}", flush=True)
        with (args.output / f"{mode}.log").open("w") as log:
            subprocess.run(
                [sys.executable, "-m", __spec__.name, str(args.model_dir), str(args.payload),
                 str(args.output), "--mode", mode],
                check=True, stdout=log, stderr=subprocess.STDOUT, env=env,
            )


if __name__ == "__main__":
    main()
