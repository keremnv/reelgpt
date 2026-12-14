"""Execute Open Video Stage B.2 per-worker gates, sequential LoRA training, telemetry, and 1T/MT evaluation."""

import argparse
from inspect import signature
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import torch
from peft import PeftModel
from transformers import AutoProcessor, GenerationConfig, GenerationMixin

from experiments.gemma.e01.prepare import verify_metadata
from experiments.gemma.e01.run import GemmaChatTokenizer
from experiments.gemma.validate import (
    adapter_digest, conversation, json_digest, load_foundation, memory,
    negative_checks, probe_logits, read_json, save_state, snapshot, sync_time, verify_checkpoint,
)
from experiments.longitudinal.train_eval import resolve_eos_ids
from experiments.open_video.stage_a_run import score_nll_chunked
from experiments.open_video.stage_a2_prepare import PROBES
from experiments.open_video.stage_b1_run import (
    check_parity, enable_gc_if_required, inject_stage_b1_adapter, unload_clean_b1, verify_stage_b1_trainables,
)
from experiments.open_video.stage_b2_prepare import MT_PROBES, validate_inputs
from experiments.phase2.train_eval import _decode_completion, generate_batch_phase2, make_optimizer
from reelgpt.gemma_loss import gemma_causal_loss
from reelgpt.run import digest, write_json
from reelgpt.train import frozen_digest

ALL_MODES = ("gate1-reference", "gate1-save", "gate2-b0r24", "train-all", "evaluate")
GATE1_MODES = ("gate1-reference", "gate1-save", "gate1-resume")
MODULE_KEY_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(self_attn|mlp)\.([a-z_]+)$")
PARAM_KEY_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(self_attn|mlp)\.([a-z_]+)\.lora_([AB])\.default\.weight$")


def _iter_lora_modules(model):
    for name, module in model.named_modules():
        if not (hasattr(module, "lora_A") and hasattr(module, "lora_B")):
            continue
        if "default" not in module.lora_A or "default" not in module.lora_B:
            continue
        m = MODULE_KEY_RE.search(name)
        if not m:
            continue
        layer_idx = int(m.group(1))
        block_kind = m.group(2)
        proj_name = m.group(3)
        short_key = f"L{layer_idx:02d}.{block_kind}.{proj_name}"
        yield short_key, layer_idx, block_kind, proj_name, module


@torch.no_grad()
def snapshot_lora_ab(model) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Clone current FP32 (A, B) weights per LoRA module for exact O(r^2) single-step update norms."""
    out = {}
    for short_key, _, _, _, module in _iter_lora_modules(model):
        A = module.lora_A["default"].weight.detach().float().clone()
        B = module.lora_B["default"].weight.detach().float().clone()
        out[short_key] = (A, B)
    return out


@torch.no_grad()
def collect_module_gradients(model, *, detailed: bool = False) -> dict:
    """Collect exact FP32 L2 gradient norms for A/B and attention/MLP after loss.backward()."""
    g_a_sq = 0.0
    g_b_sq = 0.0
    g_attn_sq = 0.0
    g_mlp_sq = 0.0
    per_mod: dict[str, dict[str, float]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad or param.grad is None:
            continue
        m = PARAM_KEY_RE.search(name)
        if not m:
            continue
        layer_idx = int(m.group(1))
        block_kind = m.group(2)
        proj_name = m.group(3)
        ab = m.group(4)
        short_key = f"L{layer_idx:02d}.{block_kind}.{proj_name}"
        g_sq = float(param.grad.detach().float().pow(2).sum().item())
        if ab == "A":
            g_a_sq += g_sq
        else:
            g_b_sq += g_sq
        if block_kind == "self_attn":
            g_attn_sq += g_sq
        else:
            g_mlp_sq += g_sq
        if detailed:
            bucket = per_mod.setdefault(short_key, {"g_A": 0.0, "g_B": 0.0})
            bucket[f"g_{ab}"] = round(math.sqrt(g_sq), 6)

    result = {
        "g_total": round(math.sqrt(g_a_sq + g_b_sq), 6),
        "g_A": round(math.sqrt(g_a_sq), 6),
        "g_B": round(math.sqrt(g_b_sq), 6),
        "g_attn": round(math.sqrt(g_attn_sq), 6),
        "g_mlp": round(math.sqrt(g_mlp_sq), 6),
    }
    if detailed:
        result["per_module"] = per_mod
    return result


@torch.no_grad()
def compute_module_update_norms(
    model,
    scaling: float,
    *,
    prev_ab: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    detailed: bool = False,
    include_per_layer: bool = False,
) -> dict:
    """Compute exact FP32 ||(alpha/r) B @ A||_F (and optional single-step ||dW||_F) in O(r^2 * (in + out))."""
    scale_sq = scaling ** 2
    total_sq = 0.0
    attn_sq = 0.0
    mlp_sq = 0.0
    step_total_sq = 0.0
    step_attn_sq = 0.0
    step_mlp_sq = 0.0
    per_mod: dict[str, dict[str, float]] = {}
    per_layer_sq: dict[int, dict[str, float]] = {}

    for short_key, layer_idx, block_kind, _, module in _iter_lora_modules(model):
        A = module.lora_A["default"].weight.detach().float()
        B = module.lora_B["default"].weight.detach().float()
        btb = B.T @ B
        aat = A @ A.T
        fro_sq = max(0.0, float(torch.sum(btb * aat).item())) * scale_sq
        total_sq += fro_sq
        if block_kind == "self_attn":
            attn_sq += fro_sq
        else:
            mlp_sq += fro_sq

        step_sq = None
        if prev_ab is not None:
            pA, pB = prev_ab[short_key]
            prev_sq = max(0.0, float(torch.sum((pB.T @ pB) * (pA @ pA.T)).item())) * scale_sq
            # Exact cross term: Tr((B^T pB)(pA A^T)) = sum((B^T pB) * (A pA^T))
            cross = float(torch.sum((B.T @ pB) * (A @ pA.T)).item()) * scale_sq
            step_sq = max(0.0, fro_sq + prev_sq - 2.0 * cross)
            step_total_sq += step_sq
            if block_kind == "self_attn":
                step_attn_sq += step_sq
            else:
                step_mlp_sq += step_sq

        if detailed:
            entry = {"delta_w_fro": round(math.sqrt(fro_sq), 6)}
            if step_sq is not None:
                entry["step_delta_w_fro"] = round(math.sqrt(step_sq), 6)
            per_mod[short_key] = entry

        if include_per_layer:
            bucket = per_layer_sq.setdefault(layer_idx, {"total_sq": 0.0, "attn_sq": 0.0, "mlp_sq": 0.0})
            bucket["total_sq"] += fro_sq
            if block_kind == "self_attn":
                bucket["attn_sq"] += fro_sq
            else:
                bucket["mlp_sq"] += fro_sq

    result = {
        "total_delta_w_fro": round(math.sqrt(total_sq), 6),
        "attn_delta_w_fro": round(math.sqrt(attn_sq), 6),
        "mlp_delta_w_fro": round(math.sqrt(mlp_sq), 6),
    }
    if prev_ab is not None:
        result["step_total_delta_w_fro"] = round(math.sqrt(step_total_sq), 6)
        result["step_attn_delta_w_fro"] = round(math.sqrt(step_attn_sq), 6)
        result["step_mlp_delta_w_fro"] = round(math.sqrt(step_mlp_sq), 6)
    if detailed:
        result["per_module"] = per_mod
    if include_per_layer:
        result["per_layer"] = {
            str(k): {
                "delta_w_fro": round(math.sqrt(v["total_sq"]), 6),
                "attn_fro": round(math.sqrt(v["attn_sq"]), 6),
                "mlp_fro": round(math.sqrt(v["mlp_sq"]), 6),
            }
            for k, v in sorted(per_layer_sq.items())
        }
    return result


def verify_standard_lora_scaling(model, arm_spec: dict) -> float:
    cfg = model.peft_config["default"]
    if getattr(cfg, "use_rslora", False):
        raise ValueError(f"rsLoRA is strictly prohibited in Stage B.2 ({arm_spec['slug']})")
    if cfg.r != arm_spec["rank"] or cfg.lora_alpha != arm_spec["alpha"]:
        raise ValueError(f"Adapter rank/alpha mismatch: got r={cfg.r}, alpha={cfg.lora_alpha}")
    return float(cfg.lora_alpha) / float(cfg.r)


def contract_for(
    payload, manifest, run_id, seed, examples, *, theme, arm, arm_spec, parent_step=None, parent_lineage=None,
):
    protocol = manifest["protocol"]
    binding = {
        "experiment": protocol["experiment"],
        "worker_id": manifest["worker_id"],
        "source_revision": os.environ["REELGPT_SOURCE_REVISION"],
        "manifest_sha256": digest(payload / "manifest.json"),
        "model_revision": manifest["foundation"]["revision"],
        "dtype": "bfloat16",
        "attention": "eager",
        "loss_path": protocol["loss"],
        "chunk_tokens": protocol["chunk_tokens"],
        "theme": theme,
        "arm": arm,
        "slug": arm_spec["slug"],
        "rank": arm_spec["rank"],
        "alpha": arm_spec["alpha"],
        "use_rslora": False,
        "modules_targeted": arm_spec["modules_targeted"],
        "trainable_params": arm_spec["trainable_params"],
        "gradient_checkpointing": arm_spec["gradient_checkpointing"],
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


def load_verified_parent_checkpoint(
    base, payload, manifest, run_id, theme, arm_spec, prefix_examples, *, trainable=True,
):
    """Fail-closed verification and load of a Stage A.2 or Stage B.1 step-32 parent checkpoint."""
    protocol = manifest["protocol"]
    parent_meta = manifest["parent_checkpoints"][run_id]
    ckpt = payload / "parent_checkpoints" / run_id / "step-32"
    report = read_json(payload / "parent_checkpoints" / f"{run_id}.json")
    if digest(ckpt / "manifest.json") != parent_meta["checkpoint_manifest_sha256"]:
        raise ValueError(f"Parent checkpoint manifest SHA-256 mismatch: {run_id}")

    expected_contract = dict(parent_meta["expected_contract"])
    prefix_sha = protocol["streams"][theme]["prefix_tokens_sha256"]
    if (
        expected_contract.get("model_revision") != manifest["foundation"]["revision"]
        or expected_contract.get("dtype") != "bfloat16"
        or expected_contract.get("attention") != "eager"
        or expected_contract.get("loss_path") != protocol["loss"]
        or expected_contract.get("chunk_tokens") != protocol["chunk_tokens"]
        or expected_contract.get("tokens_sha256") != prefix_sha
        or expected_contract.get("torch_version") != torch.__version__
        or expected_contract.get("gpu") != torch.cuda.get_device_name()
        or expected_contract.get("deterministic") is not True
        or expected_contract.get("tf32") is not False
        or expected_contract.get("cublas_workspace") != os.environ["CUBLAS_WORKSPACE_CONFIG"]
    ):
        raise ValueError(f"Parent contract runtime/environment binding mismatch for {run_id}")

    verify_checkpoint(ckpt, expected_contract, 32)
    model = PeftModel.from_pretrained(base, ckpt, is_trainable=trainable, local_files_only=True)
    verify_standard_lora_scaling(model, arm_spec)

    if not trainable:
        model.eval()
        reloaded_digest = adapter_digest(model)
        if reloaded_digest != report["checkpoint_snapshots"]["32"]["adapter_sha256"]:
            raise ValueError(f"Parent inference reload adapter digest mismatch on {run_id}")
        return model, None, None, report

    names = verify_stage_b1_trainables(model, arm_spec)
    enable_gc_if_required(model, base, arm_spec)
    optimizer = make_optimizer(model, protocol["learning_rate"])
    optimizer.load_state_dict(torch.load(ckpt / "optimizer.pt", map_location="cpu", weights_only=True))
    rng = torch.load(ckpt / "rng.pt", map_location="cpu", weights_only=True)
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state(rng["cuda"])

    snap = snapshot(model, optimizer, prefix_examples)
    expected_snap = report["checkpoint_snapshots"]["32"]
    if snap != expected_snap:
        raise ValueError(
            f"Parent step-32 continuation snapshot parity failed on {run_id}: got {snap} vs expected {expected_snap}"
        )
    return model, optimizer, names, report


def longest_subset(examples, count=4, *, start_offset=0):
    sub = examples[start_offset:]
    rank = sorted(range(len(sub)), key=lambda i: (-len(sub[i]["input_ids"]), i))
    selected_rel = sorted(rank[:count])
    selected_abs = [start_offset + i for i in selected_rel]
    return selected_abs, [examples[i] for i in selected_abs]


def run_gate1_mode(base, mode, payload, out, manifest, encoded_streams):
    """Gate 1 (Worker 1): 3-PID B5b GC continuation recovery smoke from verified Stage B.1 step-32."""
    protocol = manifest["protocol"]
    g1_cfg = protocol["gate1"]
    arm = g1_cfg["arm"]
    theme = g1_cfg["theme"]
    seed = g1_cfg["seed"]
    parent_run_id = g1_cfg["parent_run_id"]
    base_step = g1_cfg["parent_step"]
    cut_rel = g1_cfg["cut"]
    cut_abs = base_step + cut_rel
    arm_spec = protocol["arms"][arm]
    chunk_tokens = protocol["chunk_tokens"]

    stream_examples = encoded_streams[theme]
    prefix_examples = stream_examples[:base_step]
    selected_abs, examples = longest_subset(stream_examples, g1_cfg["windows"], start_offset=base_step)
    parent_meta = manifest["parent_checkpoints"][parent_run_id]
    parent_lineage = {
        "source_kind": parent_meta["source_kind"],
        "source_run_id": parent_meta["source_run_id"],
        "parent_step": base_step,
        "parent_checkpoint_manifest_sha256": parent_meta["checkpoint_manifest_sha256"],
    }
    binding = contract_for(
        payload, manifest, "gate1-b5b-continuation", seed, examples,
        theme=theme, arm=arm, arm_spec=arm_spec, parent_step=base_step, parent_lineage=parent_lineage,
    )
    checkpoint = out / f"smoke-checkpoint-{cut_abs}"
    resumed = mode == "gate1-resume"
    base_frozen = frozen_digest(base)

    parent_exact = False
    if resumed:
        verify_checkpoint(checkpoint, binding, cut_abs)
        model = PeftModel.from_pretrained(base, checkpoint, is_trainable=True, local_files_only=True)
        verify_standard_lora_scaling(model, arm_spec)
        names = verify_stage_b1_trainables(model, arm_spec)
        enable_gc_if_required(model, base, arm_spec)
        optimizer = make_optimizer(model, protocol["learning_rate"])
        optimizer.load_state_dict(torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True))
        rng = torch.load(checkpoint / "rng.pt", map_location="cpu", weights_only=True)
        torch.set_rng_state(rng["cpu"])
        torch.cuda.set_rng_state(rng["cuda"])
    else:
        model, optimizer, names, _ = load_verified_parent_checkpoint(
            base, payload, manifest, parent_run_id, theme, arm_spec, prefix_examples, trainable=True,
        )
        parent_exact = True

    initial = snapshot(model, optimizer, examples)
    peft_frozen = frozen_digest(model)
    start_rel = cut_rel if resumed else 0
    end_rel = cut_rel if mode == "gate1-save" else len(examples)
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
            raise ValueError(f"Non-finite Gate 1 B5b continuation loss at step {base_step + offset + 1}")
        steps.append({
            "step": base_step + offset + 1,
            "source_exposure": selected_abs[offset] + 1,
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
        raise ValueError("Frozen foundation parameters changed during Gate 1")
    if mode == "gate1-save":
        save_state(model, optimizer, checkpoint, binding, cut_abs)
    final_snap = snapshot(model, optimizer, examples)
    del optimizer
    unloaded = unload_clean_b1(model, base_frozen)
    write_json(out / f"{mode}.json", {
        "contract": binding,
        "pid": os.getpid(),
        "arm": arm,
        "parent_step32_exact_match": parent_exact,
        "trainable_names_count": len(names),
        "trainable_names_sha256": json_digest(names),
        "selected_exposures": [s + 1 for s in selected_abs],
        "foundation_sha256": base_frozen,
        "peft_frozen_sha256": peft_frozen,
        "initial": initial,
        "midpoint": midpoint,
        "final": final_snap,
        "memory": training_memory,
        "steps": steps,
    })
    return unloaded, base_frozen


def verify_gate1(out, protocol):
    ref, saved, resumed = (read_json(out / f"{mode}.json") for mode in GATE1_MODES)
    g1_cfg = protocol["gate1"]
    base_step = g1_cfg["parent_step"]
    cut_rel = g1_cfg["cut"]
    cut_abs = base_step + cut_rel
    total_abs = base_step + g1_cfg["windows"]
    arm_spec = protocol["arms"][g1_cfg["arm"]]
    limit = g1_cfg["peak_reserved_limit_gib"] * 1024**3

    def points(row):
        return [(p["step"], p["source_exposure"], p["loss"], p["tokens"]) for p in row["steps"]]

    checkpoint = out / f"smoke-checkpoint-{cut_abs}"
    checks = {
        "distinct_processes": len({r["pid"] for r in (ref, saved, resumed)}) == 3,
        "foundation_same": len({r["foundation_sha256"] for r in (ref, saved, resumed)}) == 1,
        "parent_step32_exact_match": bool(ref["parent_step32_exact_match"] and saved["parent_step32_exact_match"]),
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
            and resumed["initial"]["optimizer"]["slots"] == arm_spec["adamw_slots"]
        ),
        "adamw_slots_and_step_end": (
            resumed["final"]["optimizer"]["steps"] == [total_abs]
            and resumed["final"]["optimizer"]["slots"] == arm_spec["adamw_slots"]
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
    write_json(out / "gate1-verification.json", {"checks": checks, "passed": all(checks.values())})
    if not all(checks.values()):
        raise ValueError(f"Stage B.2 Gate 1 (B5b continuation recovery) failed: {checks}")


def run_gate2_b0r24(base, payload, out, manifest, encoded_streams):
    """Gate 2 (Worker 2): B0r24 fresh scope, zero-init, 4-step stability & per-module telemetry gate."""
    protocol = manifest["protocol"]
    g2_cfg = protocol["gate2"]
    arm = g2_cfg["arm"]
    theme = g2_cfg["theme"]
    seed = g2_cfg["seed"]
    arm_spec = protocol["arms"][arm]
    chunk_tokens = protocol["chunk_tokens"]
    limit = g2_cfg["peak_reserved_limit_gib"] * 1024**3

    selected_abs, examples = longest_subset(encoded_streams[theme], g2_cfg["windows"], start_offset=0)
    base_frozen = frozen_digest(base)
    base_logits = probe_logits(base, examples)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, names, targets = inject_stage_b1_adapter(base, arm_spec, manifest["foundation"]["revision"])
    scaling = verify_standard_lora_scaling(model, arm_spec)
    if any(p.count_nonzero().item() for name, p in model.named_parameters() if ".lora_B." in name):
        raise ValueError("Gate 2 B0r24 initial lora_B contribution differs from zero")
    optimizer = make_optimizer(model, protocol["learning_rate"])
    initial = snapshot(model, optimizer, examples)
    if initial["probe_logits_sha256"] != base_logits:
        raise ValueError("Gate 2 B0r24 step-0 logits differ from frozen foundation")
    peft_frozen = frozen_digest(model)

    steps = []
    torch.cuda.reset_peak_memory_stats()
    for offset, example in enumerate(examples):
        model.train()
        tensors = {k: torch.tensor([example[k]], device="cuda") for k in ("input_ids", "labels")}
        prev_ab = snapshot_lora_ab(model)
        started = sync_time()
        optimizer.zero_grad(set_to_none=True)
        loss = gemma_causal_loss(model, **tensors, chunk_tokens=chunk_tokens)
        loss.backward()
        grad_info = collect_module_gradients(model, detailed=True)
        optimizer.step()
        seconds = sync_time() - started
        norm_info = compute_module_update_norms(model, scaling, prev_ab=prev_ab, detailed=True)
        nll = loss.item()
        params_finite = all(torch.isfinite(p).all().item() for p in model.parameters() if p.requires_grad)
        del loss, tensors, prev_ab
        if not math.isfinite(nll) or not params_finite:
            raise ValueError(f"Gate 2 B0r24 numerical instability at step {offset + 1}: loss={nll}")
        steps.append({
            "step": offset + 1,
            "source_exposure": selected_abs[offset] + 1,
            "loss": nll,
            "sequence_tokens": len(example["input_ids"]),
            "tokens": example["supervised_tokens"],
            "update_s": seconds,
            "grad_norms": grad_info,
            "update_norms": norm_info,
        })

    training_memory = memory()
    if peft_frozen != frozen_digest(model):
        raise ValueError("Frozen foundation parameters changed during Gate 2")
    final_snap = snapshot(model, optimizer, examples)
    del optimizer
    unloaded = unload_clean_b1(model, base_frozen)

    checks = {
        "exact_params_786432": targets["expected_trainable_parameters"] == 786432,
        "exact_modules_8": targets["modules_targeted"] == 8,
        "exact_adamw_slots_16": len(names) == 16 and final_snap["optimizer"]["slots"] == 16,
        "zero_ple_and_mm_leaks": targets["unintended_ple_modules"] == 0 and targets["unintended_multimodal_modules"] == 0,
        "standard_scaling_alpha_over_r_2": abs(scaling - 2.0) < 1e-12,
        "step_0_matches_base_logits": True,
        "all_4_steps_finite": len(steps) == g2_cfg["windows"],
        "per_module_telemetry_complete": all(len(s["update_norms"]["per_module"]) == 8 for s in steps),
        "adapter_changed": initial["adapter_sha256"] != final_snap["adapter_sha256"],
        "longest_window_memory_passed": training_memory["gpu_peak_reserved_bytes"] <= limit,
    }
    write_json(out / "gate2-b0r24.json", {
        "pid": os.getpid(),
        "arm": arm,
        "slug": arm_spec["slug"],
        "selected_exposures": [s + 1 for s in selected_abs],
        "targets": targets,
        "foundation_sha256": base_frozen,
        "checks": checks,
        "passed": all(checks.values()),
        "memory": training_memory,
        "steps": steps,
    })
    if not all(checks.values()):
        raise ValueError(f"Stage B.2 Gate 2 (B0r24 fresh scope & stability) failed: {checks}")
    return unloaded, base_frozen


def run_trajectory(base, base_frozen, payload, out, manifest, run_spec, encoded_streams):
    """Train one Stage B.2 trajectory (either continued from verified step-32 parent or fresh from step-0)."""
    protocol = manifest["protocol"]
    run_id = run_spec["run_id"]
    theme = run_spec["theme"]
    arm = run_spec["arm"]
    seed = run_spec["seed"]
    start_mode = run_spec["start_mode"]
    arm_spec = protocol["arms"][arm]
    chunk_tokens = protocol["chunk_tokens"]
    examples = encoded_streams[theme]
    prefix_n = protocol["prefix_exposures"]
    exposure_order = manifest["streams"][theme]["exposure_order"]
    canonical_id = f"{protocol['experiment'].removeprefix('gemma-')}-{run_id}"
    detailed_telemetry = bool(arm_spec["per_step_module_telemetry"])

    print(
        f"Training {run_id} ({arm_spec['slug']}, theme={theme}, mode={start_mode}, "
        f"params={arm_spec['trainable_params']:,}, gc={arm_spec['gradient_checkpointing']})",
        flush=True,
    )

    arm_dir = out / run_id
    arm_dir.mkdir()
    checkpoint_digests = {}
    checkpoint_snaps = {}
    checkpoint_adapter_norms = {}
    parent_lineage = None
    targets = None

    if start_mode == "continue":
        parent_meta = manifest["parent_checkpoints"][run_id]
        parent_lineage = {
            "source_kind": parent_meta["source_kind"],
            "source_run_id": parent_meta["source_run_id"],
            "parent_step": 32,
            "parent_checkpoint_manifest_sha256": parent_meta["checkpoint_manifest_sha256"],
        }
        model, optimizer, names, parent_report = load_verified_parent_checkpoint(
            base, payload, manifest, run_id, theme, arm_spec, examples[:prefix_n], trainable=True,
        )
        scaling = verify_standard_lora_scaling(model, arm_spec)
        peft_frozen = frozen_digest(model)
        start_step = prefix_n
        parent_step = prefix_n
        checkpoint_digests["32"] = parent_meta["checkpoint_manifest_sha256"]
        checkpoint_snaps["32"] = parent_report["checkpoint_snapshots"]["32"]
        checkpoint_adapter_norms["32"] = compute_module_update_norms(
            model, scaling, detailed=detailed_telemetry, include_per_layer=True,
        )
        exposure_zero_verified = None
    elif start_mode == "fresh":
        base_logits = probe_logits(base, examples)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model, names, targets = inject_stage_b1_adapter(base, arm_spec, manifest["foundation"]["revision"])
        scaling = verify_standard_lora_scaling(model, arm_spec)
        if any(p.count_nonzero().item() for name, p in model.named_parameters() if ".lora_B." in name):
            raise ValueError(f"Initial adapter contribution differs from zero: {run_id}")
        enable_gc_if_required(model, base, arm_spec)
        optimizer = make_optimizer(model, protocol["learning_rate"])
        if optimizer.state:
            raise ValueError(f"Fresh optimizer unexpectedly non-empty: {run_id}")
        initial = snapshot(model, optimizer, examples)
        if initial["probe_logits_sha256"] != base_logits:
            raise ValueError(f"Exposure-zero adapter logits differ from frozen foundation: {run_id}")
        peft_frozen = frozen_digest(model)
        c0 = contract_for(
            payload, manifest, canonical_id, seed, examples,
            theme=theme, arm=arm, arm_spec=arm_spec, parent_step=None,
        )
        save_state(model, optimizer, arm_dir / "step-0", c0, 0)
        start_step = 0
        parent_step = 0
        checkpoint_digests["0"] = digest(arm_dir / "step-0" / "manifest.json")
        checkpoint_snaps["0"] = initial
        checkpoint_adapter_norms["0"] = compute_module_update_norms(
            model, scaling, detailed=detailed_telemetry, include_per_layer=True,
        )
        exposure_zero_verified = True
    else:
        raise ValueError(f"Unsupported start_mode: {start_mode}")

    steps = []
    allow_unstable = arm in set(protocol.get("allow_arm_numerical_instability_stop", []))
    unstable_failure = None
    reached_step = start_step

    torch.cuda.reset_peak_memory_stats()
    for ordinal in range(start_step + 1, len(examples) + 1):
        model.train()
        example = examples[ordinal - 1]
        tensors = {k: torch.tensor([example[k]], device="cuda") for k in ("input_ids", "labels")}
        prev_ab = snapshot_lora_ab(model) if detailed_telemetry else None
        started = sync_time()
        optimizer.zero_grad(set_to_none=True)
        loss = gemma_causal_loss(model, **tensors, chunk_tokens=chunk_tokens)
        loss.backward()
        grad_info = collect_module_gradients(model, detailed=detailed_telemetry)
        optimizer.step()
        seconds = sync_time() - started
        norm_info = compute_module_update_norms(
            model, scaling, prev_ab=prev_ab, detailed=detailed_telemetry, include_per_layer=False,
        )
        nll = loss.item()
        params_finite = all(torch.isfinite(p).all().item() for p in model.parameters() if p.requires_grad)
        del loss, tensors, prev_ab

        if not math.isfinite(nll) or not params_finite:
            msg = f"Numerical instability in {run_id} at exposure {ordinal}: loss={nll}, params_finite={params_finite}"
            if allow_unstable:
                print(f"WARNING: {msg} — stopping {run_id} cleanly without modifying lr=3e-4.", flush=True)
                unstable_failure = {
                    "failed_step": ordinal,
                    "last_valid_step": reached_step,
                    "experience_id": exposure_order[ordinal - 1],
                    "loss_finite": math.isfinite(nll),
                    "params_finite": params_finite,
                    "note": "Stopped cleanly per Stage B.2 protocol without modifying lr=3e-4",
                }
                break
            raise ValueError(msg)

        reached_step = ordinal
        steps.append({
            "step": ordinal,
            "experience_id": exposure_order[ordinal - 1],
            "loss": nll,
            "sequence_tokens": len(example["input_ids"]),
            "supervised_tokens": example["supervised_tokens"],
            "update_s": seconds,
            "grad_norms": grad_info,
            "update_norms": norm_info,
        })

        if ordinal in protocol["checkpoints"]:
            ckpt_contract = contract_for(
                payload, manifest, canonical_id, seed, examples,
                theme=theme, arm=arm, arm_spec=arm_spec,
                parent_step=parent_step, parent_lineage=parent_lineage,
            )
            save_state(model, optimizer, arm_dir / f"step-{ordinal}", ckpt_contract, ordinal)
            checkpoint_digests[str(ordinal)] = digest(arm_dir / f"step-{ordinal}" / "manifest.json")
            checkpoint_snaps[str(ordinal)] = snapshot(model, optimizer, examples[:ordinal])
            checkpoint_adapter_norms[str(ordinal)] = compute_module_update_norms(
                model, scaling, detailed=detailed_telemetry, include_per_layer=True,
            )
            parent_step = ordinal
            write_json(arm_dir / "progress.json", {
                "run_id": run_id,
                "reached_step": reached_step,
                "steps_completed_in_worker": len(steps),
                "memory": memory(),
            })

    training_memory = memory()
    if frozen_digest(model) != peft_frozen:
        raise ValueError(f"Frozen foundation changed during {run_id}")
    if unstable_failure is None:
        expected_steps = len(examples) - start_step
        expected_tok = sum(ex["supervised_tokens"] for ex in examples[start_step:])
        if len(steps) != expected_steps or sum(s["supervised_tokens"] for s in steps) != expected_tok:
            raise ValueError(f"Actual step/token count mismatch in {run_id}")

    del optimizer
    unloaded = unload_clean_b1(model, base_frozen)

    write_json(out / f"{run_id}.json", {
        "run_id": run_id,
        "canonical_id": canonical_id,
        "theme": theme,
        "arm": arm,
        "slug": arm_spec["slug"],
        "seed": seed,
        "start_mode": start_mode,
        "start_step": start_step,
        "reached_step": reached_step,
        "parent_lineage": parent_lineage,
        "status": "completed" if unstable_failure is None else "numerically_unstable",
        "unstable_failure": unstable_failure,
        "pid": os.getpid(),
        "loss_path": protocol["loss"],
        "chunk_tokens": chunk_tokens,
        "learning_rate": protocol["learning_rate"],
        "scaling_alpha_over_r": scaling,
        "use_rslora": False,
        "gradient_checkpointing": arm_spec["gradient_checkpointing"],
        "modules_targeted": arm_spec["modules_targeted"],
        "adamw_slots": arm_spec["adamw_slots"],
        "trainable_params": arm_spec["trainable_params"],
        "trainable_names_sha256": json_digest(names),
        "targets": targets,
        "foundation_sha256": base_frozen,
        "peft_frozen_sha256": peft_frozen,
        "exposure_zero_matches_base_logits": exposure_zero_verified,
        "checkpoint_snapshots": checkpoint_snaps,
        "checkpoint_manifest_digests": checkpoint_digests,
        "checkpoint_adapter_norms": checkpoint_adapter_norms,
        "memory": training_memory,
        "total_update_s": sum(s["update_s"] for s in steps),
        "worker_supervised_tokens": sum(s["supervised_tokens"] for s in steps),
        "steps": steps,
    })
    return unloaded


@torch.inference_mode()
def score_nll_suite_b2(model, protocol, food_ret, scitech_ret, heldout, held_examples, trained_theme, ordinal):
    chunk_tokens = protocol["chunk_tokens"]

    def score_list(plist, is_trained_theme):
        out_rows = []
        for probe in plist:
            scores = score_nll_chunked(model, probe["example"], probe["prefix_tokens"], chunk_tokens)
            out_rows.append({
                "probe_id": probe["probe_id"],
                "theme": probe["theme"],
                "experience_id": probe["experience_id"],
                "niche_ordinal": probe["niche_ordinal"],
                "niche_half": probe["niche_half"],
                "segment": probe["segment"],
                "append_half": probe["append_half"],
                "channel": probe["channel"],
                "under_8_tokens": probe["under_8_tokens"],
                "seen": bool(is_trained_theme and probe["niche_ordinal"] <= ordinal),
                "prefix_tokens": probe["prefix_tokens"],
                **scores,
            })
        return out_rows

    food_scores = score_list(food_ret, trained_theme == "food")
    scitech_scores = score_list(scitech_ret, trained_theme == "scitech")
    ami_scores = [
        {"experience_id": row["experience_id"], **score_nll_chunked(model, ex, 16, chunk_tokens)}
        for row, ex in zip(heldout, held_examples, strict=True)
    ]
    return food_scores, scitech_scores, ami_scores


@torch.inference_mode()
def evaluate_single_turn_state(
    model, tokenizer, probes_spec, protocol, food_ret, scitech_ret, heldout, held_examples,
    state_id, theme, arm, seed, ordinal,
):
    model.eval()
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError(f"Unfrozen parameter detected during 1T evaluation of {state_id}")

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

    food_scores, scitech_scores, ami_scores = score_nll_suite_b2(
        model, protocol, food_ret, scitech_ret, heldout, held_examples, theme, ordinal,
    )
    nll_done = sync_time()

    return {
        "state_id": state_id,
        "theme": theme,
        "arm": arm,
        "seed": seed,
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


@torch.inference_mode()
def run_multiturn_rollout(
    model,
    tokenizer,
    sessions_list: list[dict],
    *,
    system_message: str,
    generation_config: GenerationConfig,
    eos_ids: set[int],
    device: torch.device,
    batch_size: int,
    max_new_tokens_per_turn: int,
    sample_seed: int | None = None,
) -> list[dict]:
    """Run lockstep isolated multi-turn rollouts feeding each model's own cleaned replies forward."""
    generation_options = {}
    if "use_model_defaults" in signature(GenerationMixin.generate).parameters:
        generation_options["use_model_defaults"] = False

    n_sessions = len(sessions_list)
    n_turns = len(sessions_list[0]["turns"])
    histories = [[{"role": "system", "content": system_message}] for _ in range(n_sessions)]
    turn_outputs: list[list[dict]] = [[] for _ in range(n_sessions)]

    prev_padding = tokenizer.padding_side
    try:
        tokenizer.padding_side = "left"
        for turn_idx in range(n_turns):
            for idx, sess in enumerate(sessions_list):
                histories[idx].append({"role": "user", "content": sess["turns"][turn_idx]})

            for start in range(0, n_sessions, batch_size):
                end = min(start + batch_size, n_sessions)
                chunk_histories = histories[start:end]
                batch = tokenizer.apply_chat_template(
                    chunk_histories,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                    padding=True,
                ).to(device)
                prompt_lengths = batch["attention_mask"].sum(dim=1).tolist()

                if sample_seed is not None:
                    rng_devices = [device.index or 0] if device.type == "cuda" else []
                    with torch.random.fork_rng(devices=rng_devices):
                        torch.manual_seed(sample_seed + turn_idx * 100 + start)
                        out = model.generate(**batch, generation_config=generation_config, **generation_options)
                else:
                    out = model.generate(**batch, generation_config=generation_config, **generation_options)

                prompt_width = batch["input_ids"].shape[1]
                for local_i, completion in enumerate(out[:, prompt_width:]):
                    global_i = start + local_i
                    res = _decode_completion(tokenizer, completion.tolist(), eos_ids, preserve_raw=True)
                    histories[global_i].append({"role": "assistant", "content": res["reply"]})
                    turn_outputs[global_i].append({
                        "turn": turn_idx + 1,
                        "user_prompt": sessions_list[global_i]["turns"][turn_idx],
                        "prompt_tokens": int(prompt_lengths[local_i]),
                        "cap_hit": not res["eos_terminated"] and res["reply_tokens"] == max_new_tokens_per_turn,
                        **res,
                    })
                del batch, out
    finally:
        tokenizer.padding_side = prev_padding

    return [
        {
            "id": sess["id"],
            "family": sess["family"],
            "title": sess["title"],
            "sample": bool(sess.get("sample", False)),
            "prompted_association_only": bool(sess.get("prompted_association_only", False)),
            "turns": turns,
        }
        for sess, turns in zip(sessions_list, turn_outputs, strict=True)
    ]


@torch.inference_mode()
def evaluate_multiturn_state(
    model, tokenizer, mt_probes_spec, protocol, state_id, theme, arm, seed, ordinal,
):
    model.eval()
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError(f"Unfrozen parameter detected during MT evaluation of {state_id}")

    mt_cfg = protocol["evaluation"]["multiturn"]
    decoding = mt_probes_spec["decoding"]
    system_message = mt_probes_spec["system_message"]
    max_new_tokens = mt_cfg["max_new_tokens_per_turn"]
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
    for family, rows in mt_probes_spec["sessions"].items():
        for row in rows:
            by_id[row["id"]] = {"family": family, **row}

    ordered_sessions = [by_id[sid] for sid in mt_cfg["session_order"]]
    sampled_sessions = [s for s in ordered_sessions if s.get("sample")]

    torch.cuda.reset_peak_memory_stats()
    started = sync_time()
    greedy_out = run_multiturn_rollout(
        model, tokenizer, ordered_sessions,
        system_message=system_message, generation_config=greedy_cfg,
        eos_ids=eos_ids, device=torch.device("cuda"),
        batch_size=mt_cfg["greedy_batch_size"], max_new_tokens_per_turn=max_new_tokens,
        sample_seed=None,
    )
    greedy_done = sync_time()
    sampled_out = run_multiturn_rollout(
        model, tokenizer, sampled_sessions,
        system_message=system_message, generation_config=sampled_cfg,
        eos_ids=eos_ids, device=torch.device("cuda"),
        batch_size=mt_cfg["sampled_batch_size"], max_new_tokens_per_turn=max_new_tokens,
        sample_seed=int(sp["seed"]),
    )
    sampled_done = sync_time()

    greedy_gens = sum(len(s["turns"]) for s in greedy_out)
    sampled_gens = sum(len(s["turns"]) for s in sampled_out)
    return {
        "state_id": state_id,
        "version": mt_probes_spec["version"],
        "theme": theme,
        "arm": arm,
        "seed": seed,
        "exposure": ordinal,
        "greedy_sessions_count": len(greedy_out),
        "sampled_sessions_count": len(sampled_out),
        "greedy_generations": greedy_gens,
        "sampled_generations": sampled_gens,
        "total_generations": greedy_gens + sampled_gens,
        "timing_s": {
            "greedy": greedy_done - started,
            "sampled": sampled_done - greedy_done,
            "total": sampled_done - started,
        },
        "memory": memory(),
        "greedy_sessions": greedy_out,
        "sampled_sessions": sampled_out,
    }


def verify_chat_templates(processor, tokenizer, probes_spec, mt_probes_spec, manifest):
    protocol = manifest["protocol"]
    sys_1t = probes_spec["system_message"]
    sizes_1t = []
    for rows in probes_spec["prompts"].values():
        for row in rows:
            msgs = conversation(row["prompt"], sys_1t)
            official, = processor.apply_chat_template(
                msgs, tokenize=True, return_dict=True, add_generation_prompt=True, enable_thinking=False,
            )["input_ids"]
            wrapped = tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_1t}, {"role": "user", "content": row["prompt"]}],
                tokenize=True, add_generation_prompt=True, return_dict=False,
            )
            if official != wrapped:
                raise ValueError(f"1T chat template mismatch on {row['id']}")
            sizes_1t.append(len(official))

    sys_mt = mt_probes_spec["system_message"]
    mt_turns_checked = 0
    max_mt_prompt = 0
    for rows in mt_probes_spec["sessions"].values():
        for row in rows:
            hist = [{"role": "system", "content": sys_mt}]
            for t_idx, utext in enumerate(row["turns"]):
                hist.append({"role": "user", "content": utext})
                structured = [{**m, "content": [{"type": "text", "text": m["content"]}]} for m in hist]
                official, = processor.apply_chat_template(
                    structured, tokenize=True, return_dict=True, add_generation_prompt=True, enable_thinking=False,
                )["input_ids"]
                wrapped = tokenizer.apply_chat_template(
                    hist, tokenize=True, add_generation_prompt=True, return_dict=False,
                )
                if official != wrapped:
                    raise ValueError(f"MT chat template mismatch on {row['id']} turn {t_idx + 1}")
                mt_turns_checked += 1
                max_mt_prompt = max(max_mt_prompt, len(official))
                hist.append({"role": "assistant", "content": f"Placeholder turn {t_idx + 1}."})

    max_1t_ctx = max(sizes_1t) + protocol["evaluation"]["max_new_tokens"]
    max_mt_ctx = max_mt_prompt + 4 * protocol["evaluation"]["multiturn"]["max_new_tokens_per_turn"]
    if max(max_1t_ctx, max_mt_ctx) > manifest["model_context"]:
        raise ValueError("Evaluation context exceeds Gemma model_context limit")
    return {
        "single_turn_prompts_checked": len(sizes_1t),
        "max_single_turn_prompt_tokens": max(sizes_1t),
        "max_single_turn_context_needed": max_1t_ctx,
        "multiturn_turns_checked": mt_turns_checked,
        "max_multiturn_worst_case_context": max_mt_ctx,
    }


def run_evaluate(base, processor, payload, out, manifest, encoded_streams, food_ret, scitech_ret, heldout, held_examples):
    probes_spec = read_json(PROBES)
    mt_probes_spec = read_json(MT_PROBES)
    protocol = manifest["protocol"]
    worker_plan = manifest["worker_plan"]
    tokenizer = GemmaChatTokenizer(processor.tokenizer)

    template_summary = verify_chat_templates(processor, tokenizer, probes_spec, mt_probes_spec, manifest)
    base_frozen = frozen_digest(base)
    if base_frozen != manifest["foundation_sha256"]:
        raise ValueError("Foundation weights digest differs from locked Stage A.2/B.1 baseline")

    eval_dir = out / "evaluation"
    eval_dir.mkdir()
    write_json(eval_dir / "template-check.json", {
        **template_summary,
        "foundation_sha256": base_frozen,
        "worker_id": manifest["worker_id"],
    })

    # 1. Always verify cross-worker base foundation NLL parity (1..32 + AMI). On w1, also score 64+64+16 NLL & base MT.
    refs = manifest["eval_nll_refs"]
    parity_checks = {}
    mt_states_completed = []
    new_1t_states_completed = []
    reused_1t_states_verified = []
    exposure_zero_checks = {}
    unstable_runs = []

    print(f"[{manifest['worker_id']}] Verifying cross-worker base NLL parity", flush=True)
    t0 = sync_time()
    if worker_plan["eval_base_mt"]:
        f_s, s_s, a_s = score_nll_suite_b2(base, protocol, food_ret, scitech_ret, heldout, held_examples, None, 0)
    else:
        f_s, s_s, a_s = score_nll_suite_b2(base, protocol, food_ret[:32], scitech_ret[:32], heldout, held_examples, None, 0)
    t1 = sync_time()
    base_parity = {
        "food_32_max_abs_diff": check_parity(f_s[:32], refs["base"]["food_32_nll_sums"], "base/food_32"),
        "scitech_32_max_abs_diff": check_parity(s_s[:32], refs["base"]["scitech_32_nll_sums"], "base/scitech_32"),
        "ami_16_max_abs_diff": check_parity(a_s, refs["base"]["ami_16_nll_sums"], "base/ami_16"),
    }
    parity_checks["base"] = base_parity
    write_json(eval_dir / "base-nll-parity.json", {
        "state_id": "base", "theme": None, "arm": "base", "seed": None, "exposure": 0,
        "full_64_scored": bool(worker_plan["eval_base_mt"]),
        "nll_s": t1 - t0, "parity": base_parity,
        "food_retention_nll": f_s, "scitech_retention_nll": s_s, "ami_heldout_nll": a_s,
    })
    if worker_plan["eval_base_mt"]:
        reused_1t_states_verified.append("base")
        print(f"[{manifest['worker_id']}] Evaluating multi-turn battery on frozen base", flush=True)
        mt_base = evaluate_multiturn_state(base, tokenizer, mt_probes_spec, protocol, "base", None, "base", None, 0)
        write_json(eval_dir / "base-multiturn.json", mt_base)
        mt_states_completed.append("base")

    # Cache base probe logits per theme for fresh exposure-0 reload verification.
    base_probe_logits = {}
    for theme in {r["theme"] for r in worker_plan["runs"] if r["start_mode"] == "fresh"}:
        base_probe_logits[theme] = probe_logits(base, encoded_streams[theme])

    reused_32_set = set(worker_plan["reused_step32_evals"])
    fresh_32_set = set(worker_plan["fresh_step32_evals"])
    final_64_set = set(worker_plan["final_step64_evals"])

    # 2. Verify checkpoints & evaluate @32 and @64 for every trajectory owned by this worker.
    for run_spec in worker_plan["runs"]:
        run_id = run_spec["run_id"]
        theme = run_spec["theme"]
        arm = run_spec["arm"]
        seed = run_spec["seed"]
        start_mode = run_spec["start_mode"]
        arm_spec = protocol["arms"][arm]
        examples = encoded_streams[theme]
        canonical_id = f"{protocol['experiment'].removeprefix('gemma-')}-{run_id}"
        run_report = read_json(out / f"{run_id}.json")

        if run_report["status"] != "completed":
            unstable_runs.append({
                "run_id": run_id, "theme": theme, "arm": arm, "seed": seed,
                "reached_step": run_report["reached_step"],
                "failure": run_report["unstable_failure"],
            })
            print(f"[{manifest['worker_id']}] Run {run_id} stopped numerically unstable at step {run_report['unstable_failure']['failed_step']}", flush=True)

        # Verify saved checkpoints produced in this worker.
        if start_mode == "fresh":
            parent_step = None
            parent_lineage = None
            ckpts_to_verify = [0, *[cp for cp in protocol["checkpoints"] if cp <= run_report["reached_step"]]]
        else:
            parent_step = 32
            parent_lineage = run_report["parent_lineage"]
            ckpts_to_verify = [cp for cp in protocol["checkpoints"] if cp > 32 and cp <= run_report["reached_step"]]

        for ordinal in ckpts_to_verify:
            ckpt = out / run_id / f"step-{ordinal}"
            binding = contract_for(
                payload, manifest, canonical_id, seed, examples,
                theme=theme, arm=arm, arm_spec=arm_spec,
                parent_step=parent_step, parent_lineage=parent_lineage,
            )
            verify_checkpoint(ckpt, binding, ordinal)
            opt_state = torch.load(ckpt / "optimizer.pt", map_location="cpu", weights_only=True)["state"]
            steps_seen = {int(v["step"].item()) for v in opt_state.values()}
            if (ordinal and (steps_seen != {ordinal} or len(opt_state) != arm_spec["adamw_slots"])) or (not ordinal and opt_state):
                raise ValueError(f"AdamW state mismatch on {run_id} step-{ordinal}")
            parent_step = ordinal

            if ordinal == 0:
                model = PeftModel.from_pretrained(base, ckpt, is_trainable=False, local_files_only=True)
                model.eval()
                reloaded_digest = adapter_digest(model)
                reloaded_logits = probe_logits(model, examples)
                if reloaded_digest != run_report["checkpoint_snapshots"]["0"]["adapter_sha256"] or reloaded_logits != base_probe_logits[theme]:
                    raise ValueError(f"Exposure-zero reload equivalence failed: {run_id}")
                exposure_zero_checks[run_id] = {
                    "adapter_sha256": reloaded_digest,
                    "matches_base_logits": True,
                    "optimizer_slots": 0,
                }
                base = unload_clean_b1(model, base_frozen)
                print(f"[{manifest['worker_id']}] Verified exposure-0 checkpoint: {run_id}", flush=True)

        # Evaluate @32 state (reused parent OR freshly trained step-32).
        state_32 = f"{run_id}-step-32"
        if run_id in reused_32_set:
            print(f"[{manifest['worker_id']}] Evaluating reused @32 state (parity + 64-NLL + MT): {state_32}", flush=True)
            model, _, _, _ = load_verified_parent_checkpoint(
                base, payload, manifest, run_id, theme, arm_spec, examples[:32], trainable=False,
            )
            t0 = sync_time()
            f_s, s_s, a_s = score_nll_suite_b2(model, protocol, food_ret, scitech_ret, heldout, held_examples, theme, 32)
            t1 = sync_time()
            p_check = {
                "food_32_max_abs_diff": check_parity(f_s[:32], refs[state_32]["food_32_nll_sums"], f"{state_32}/food_32"),
                "scitech_32_max_abs_diff": check_parity(s_s[:32], refs[state_32]["scitech_32_nll_sums"], f"{state_32}/scitech_32"),
                "ami_16_max_abs_diff": check_parity(a_s, refs[state_32]["ami_16_nll_sums"], f"{state_32}/ami_16"),
            }
            parity_checks[state_32] = p_check
            write_json(eval_dir / f"{state_32}-nll-parity.json", {
                "state_id": state_32, "theme": theme, "arm": arm, "seed": seed, "exposure": 32,
                "full_64_scored": True,
                "nll_s": t1 - t0, "parity": p_check,
                "food_retention_nll": f_s, "scitech_retention_nll": s_s, "ami_heldout_nll": a_s,
            })
            reused_1t_states_verified.append(state_32)

            mt_res = evaluate_multiturn_state(model, tokenizer, mt_probes_spec, protocol, state_32, theme, arm, seed, 32)
            write_json(eval_dir / f"{state_32}-multiturn.json", mt_res)
            mt_states_completed.append(state_32)
            base = unload_clean_b1(model, base_frozen)

        elif run_id in fresh_32_set and run_report["reached_step"] >= 32:
            print(f"[{manifest['worker_id']}] Evaluating fresh @32 state (1T + 64-NLL + MT): {state_32}", flush=True)
            ckpt32 = out / run_id / "step-32"
            model = PeftModel.from_pretrained(base, ckpt32, is_trainable=False, local_files_only=True)
            model.eval()
            res_1t = evaluate_single_turn_state(
                model, tokenizer, probes_spec, protocol, food_ret, scitech_ret, heldout, held_examples,
                state_32, theme, arm, seed, 32,
            )
            write_json(eval_dir / f"{state_32}.json", res_1t)
            new_1t_states_completed.append(state_32)

            mt_res = evaluate_multiturn_state(model, tokenizer, mt_probes_spec, protocol, state_32, theme, arm, seed, 32)
            write_json(eval_dir / f"{state_32}-multiturn.json", mt_res)
            mt_states_completed.append(state_32)
            base = unload_clean_b1(model, base_frozen)

        # Evaluate @64 final state (1T + 64-NLL + MT).
        state_64 = f"{run_id}-step-64"
        if run_id in final_64_set and run_report["status"] == "completed":
            print(f"[{manifest['worker_id']}] Evaluating final @64 state (1T + 64-NLL + MT): {state_64}", flush=True)
            ckpt64 = out / run_id / "step-64"
            model = PeftModel.from_pretrained(base, ckpt64, is_trainable=False, local_files_only=True)
            model.eval()
            res_1t = evaluate_single_turn_state(
                model, tokenizer, probes_spec, protocol, food_ret, scitech_ret, heldout, held_examples,
                state_64, theme, arm, seed, 64,
            )
            write_json(eval_dir / f"{state_64}.json", res_1t)
            new_1t_states_completed.append(state_64)

            mt_res = evaluate_multiturn_state(model, tokenizer, mt_probes_spec, protocol, state_64, theme, arm, seed, 64)
            write_json(eval_dir / f"{state_64}-multiturn.json", mt_res)
            mt_states_completed.append(state_64)
            base = unload_clean_b1(model, base_frozen)

    new_1t_gens = sum(
        read_json(eval_dir / f"{sid}.json")["greedy_count"] + read_json(eval_dir / f"{sid}.json")["sampled_count"]
        for sid in new_1t_states_completed
    )
    mt_gens = sum(read_json(eval_dir / f"{sid}-multiturn.json")["total_generations"] for sid in mt_states_completed)

    write_json(out / "completed.json", {
        "experiment": protocol["experiment"],
        "worker_id": manifest["worker_id"],
        "worker_label": worker_plan.get("label", manifest["worker_id"]),
        "source_revision": os.environ["REELGPT_SOURCE_REVISION"],
        "manifest_sha256": digest(payload / "manifest.json"),
        "foundation_sha256": base_frozen,
        "parity_checks": parity_checks,
        "exposure_zero_checks": exposure_zero_checks,
        "unstable_runs": unstable_runs,
        "reused_1t_states_verified": reused_1t_states_verified,
        "new_1t_states_completed": new_1t_states_completed,
        "mt_states_completed": mt_states_completed,
        "new_1t_generations": new_1t_gens,
        "mt_generations": mt_gens,
        "total_new_generations_in_worker": new_1t_gens + mt_gens,
    })


def run(mode, model_dir, payload, output):
    torch.set_num_threads(2)
    training = mode != "evaluate"
    torch.use_deterministic_algorithms(training)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Worker GPU does not support native BF16")
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    validator = validate_inputs
    if read_json(payload / "manifest.json")["experiment"] == "gemma-open-video-stage-b3":
        from experiments.open_video.stage_b3 import validate_b3
        validator = validate_b3
    manifest, encoded_streams, food_ret, scitech_ret, heldout, held_examples = validator(
        payload, processor.tokenizer,
    )
    if verify_metadata(model_dir) != manifest["model_context"]:
        raise ValueError("Model context limit differs from manifest")
    attention = "eager" if training else manifest["protocol"]["evaluation"]["attention"]
    base, load_s = load_foundation(model_dir, attention)
    write_json(output / f"{mode}-load.json", {"load_s": load_s, "memory": memory(), "attention": attention})

    if mode in ("gate1-reference", "gate1-save"):
        run_gate1_mode(base, mode, payload, output, manifest, encoded_streams)
    elif mode == "gate2-b0r24":
        run_gate2_b0r24(base, payload, output, manifest, encoded_streams)
    elif mode == "train-all":
        base_frozen = frozen_digest(base)
        if manifest["worker_id"] == manifest["protocol"].get("gate1", {}).get("worker"):
            base, base_frozen = run_gate1_mode(base, "gate1-resume", payload, output, manifest, encoded_streams)
            verify_gate1(output, manifest["protocol"])
        elif manifest["worker_id"] == manifest["protocol"].get("gate2", {}).get("worker"):
            g2_doc = read_json(output / "gate2-b0r24.json")
            if not g2_doc.get("passed"):
                raise ValueError("Gate 2 B0r24 did not pass before train-all")
        for run_spec in manifest["worker_plan"]["runs"]:
            base = run_trajectory(base, base_frozen, payload, output, manifest, run_spec, encoded_streams)
    elif mode == "evaluate":
        run_evaluate(
            base, processor, payload, output, manifest, encoded_streams, food_ret, scitech_ret, heldout, held_examples,
        )
    else:
        raise ValueError(f"Unsupported mode: {mode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model_dir", "payload", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mode", choices=ALL_MODES)
    args = parser.parse_args()
    if args.mode:
        run(**vars(args))
        return
    manifest = read_json(args.payload / "manifest.json")
    worker_id = manifest["worker_id"]
    modes = manifest["worker_plan"]["modes"]
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")
    for mode in modes:
        print(f"Starting {manifest['experiment']} [{worker_id}] {mode}", flush=True)
        with (args.output / f"{mode}.log").open("w") as log:
            subprocess.run(
                [sys.executable, "-m", __spec__.name, str(args.model_dir), str(args.payload),
                 str(args.output), "--mode", mode],
                check=True, stdout=log, stderr=subprocess.STDOUT, env=env,
            )


if __name__ == "__main__":
    main()
