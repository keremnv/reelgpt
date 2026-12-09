"""Phase 2 sequential LoRA-coverage trainer, per-layer telemetry, batched evaluator, and non-mutating plasticity prober."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import subprocess
import time
from collections.abc import Callable
from inspect import signature
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, GenerationMixin

from experiments.longitudinal.train_eval import (
    CHAT_ASSOC_SUFFIX,
    CHAT_NEUTRAL_TRIGGER,
    chat_prefix_ids,
    resolve_eos_ids,
    score_phrases_for_prompt,
)
from experiments.phase2.lora_configs import (
    COVERAGE_CONFIGS,
    LoRACoverageConfig,
    expected_lora_params_from_model_config,
    resolve_layer_indices,
    select_target_modules,
)
from experiments.phase2.metrics import summarize_phase2_checkpoint
from reelgpt.run import digest, write_json
from reelgpt.train import frozen_digest

HERE = Path(__file__).resolve().parent
EVAL_PROMPTS_PATH = HERE / "eval_prompts.json"

BACKBONES: dict[str, dict[str, Any]] = {
    "qwen25-1.5b-instruct": {
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "is_chat_model": True,
    },
    "qwen25-1.5b-base": {
        "model_id": "Qwen/Qwen2.5-1.5B",
        "revision": "8faed761d45a263340a0528343f099c05c9a4323",
        "is_chat_model": False,
    },
    "qwen25-0.5b-instruct": {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        "is_chat_model": True,
    },
}

_LAYER_RE = re.compile(r"\.layers\.(\d+)\.(self_attn|mlp)\.([a-z_]+)")


def format_eval_prompt_ids(
    tokenizer: Any,
    prompt: str,
    *,
    system_message: str,
    is_chat_model: bool,
) -> list[int]:
    if is_chat_model:
        return chat_prefix_ids(tokenizer, prompt, system_message)
    # Explicit non-chat neutral prompt format for base (non-instruct) models.
    text = f"User: {prompt}\nAssistant:"
    return list(tokenizer.encode(text, add_special_tokens=False))


def build_phase2_training_example(
    tokenizer: Any,
    *,
    objective: str,
    target_text: str,
    cue: str | None,
    system_message: str,
    is_chat_model: bool = True,
    max_target_tokens: int = 256,
    raw_boundary_ids: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Build matched input_ids and labels for raw, raw_masked_cue, or chat objectives."""
    if objective not in ("raw", "raw_masked_cue", "chat"):
        raise ValueError(f"Unsupported objective: {objective}")

    raw_doc_eos = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    raw_doc_bos, raw_doc_eos = raw_boundary_ids or (raw_doc_eos, raw_doc_eos)
    chat_turn_eos = tokenizer.eos_token_id

    if objective == "raw":
        full_text = f"{cue}\n{target_text}" if cue else target_text
        target_ids = tokenizer.encode(full_text, add_special_tokens=False)[:max_target_tokens]
        pure_target_ids = tokenizer.encode(target_text, add_special_tokens=False)[:max_target_tokens]
        prefix_ids = [raw_doc_bos]
        supervised_ids = target_ids + [raw_doc_eos]
        input_ids = prefix_ids + supervised_ids
        labels = [-100] * len(prefix_ids) + supervised_ids
        eos_used = raw_doc_eos
    elif objective == "raw_masked_cue":
        # Raw continuation with cue prefix masked to -100 so supervised tokens match chat identically!
        cue_ids = tokenizer.encode(f"{cue}\n", add_special_tokens=False) if cue else []
        target_ids = tokenizer.encode(target_text, add_special_tokens=False)[:max_target_tokens]
        pure_target_ids = target_ids
        prefix_ids = [raw_doc_bos] + cue_ids
        supervised_ids = target_ids + [raw_doc_eos]
        input_ids = prefix_ids + supervised_ids
        labels = [-100] * len(prefix_ids) + supervised_ids
        eos_used = raw_doc_eos
    else:
        user_prompt = f"{cue}{CHAT_ASSOC_SUFFIX}" if cue else CHAT_NEUTRAL_TRIGGER
        prefix_ids = format_eval_prompt_ids(
            tokenizer, user_prompt, system_message=system_message, is_chat_model=is_chat_model
        )
        target_ids = tokenizer.encode(target_text, add_special_tokens=False)[:max_target_tokens]
        pure_target_ids = target_ids
        supervised_ids = target_ids + [chat_turn_eos]
        input_ids = prefix_ids + supervised_ids
        labels = [-100] * len(prefix_ids) + supervised_ids
        eos_used = chat_turn_eos

    return {
        "input_ids": input_ids,
        "labels": labels,
        "prefix_tokens": len(prefix_ids),
        "supervised_tokens": len(supervised_ids),
        "target_text_tokens": len(pure_target_ids),
        "eos_token_id": int(eos_used),
    }


@torch.inference_mode()
def compute_adapter_telemetry(model: Any, cfg: LoRACoverageConfig | None) -> dict[str, Any] | None:
    """Compute exact per-layer effective weight perturbation Frobenius norms ||(alpha/r)*B@A||_F without materializing d_out x d_in."""
    if cfg is None:
        return None
    scaling = cfg.scaling
    per_layer_sq: dict[int, dict[str, float]] = {}
    total_sq = 0.0
    attn_sq = 0.0
    mlp_sq = 0.0

    for name, module in model.named_modules():
        if not (hasattr(module, "lora_A") and hasattr(module, "lora_B")):
            continue
        if "default" not in module.lora_A or "default" not in module.lora_B:
            continue
        m = _LAYER_RE.search(name)
        if not m:
            continue
        layer_idx = int(m.group(1))
        block_kind = m.group(2)  # self_attn or mlp
        A = module.lora_A["default"].weight.detach().float()  # (r, in)
        B = module.lora_B["default"].weight.detach().float()  # (out, r)
        # Exact identity: ||B @ A||_F^2 = Tr((B^T B) @ (A @ A^T)) in O(r^2 * (in + out))!
        btb = B.T @ B
        aat = A @ A.T
        fro_sq = float(torch.sum(btb * aat).clamp(min=0.0).item()) * (scaling ** 2)
        total_sq += fro_sq
        bucket = per_layer_sq.setdefault(layer_idx, {"total_sq": 0.0, "attn_sq": 0.0, "mlp_sq": 0.0})
        bucket["total_sq"] += fro_sq
        if block_kind == "self_attn":
            attn_sq += fro_sq
            bucket["attn_sq"] += fro_sq
        else:
            mlp_sq += fro_sq
            bucket["mlp_sq"] += fro_sq

    per_layer = {
        str(k): {
            "delta_w_fro": round(math.sqrt(v["total_sq"]), 5),
            "attn_fro": round(math.sqrt(v["attn_sq"]), 5),
            "mlp_fro": round(math.sqrt(v["mlp_sq"]), 5),
        }
        for k, v in sorted(per_layer_sq.items())
    }
    return {
        "total_delta_w_fro": round(math.sqrt(total_sq), 5),
        "attn_delta_w_fro": round(math.sqrt(attn_sq), 5),
        "mlp_delta_w_fro": round(math.sqrt(mlp_sq), 5),
        "per_layer": per_layer,
    }


def collect_step_grad_norms(model: Any) -> tuple[float, dict[int, float]]:
    """Collect total and per-layer L2 gradient norms for trainable LoRA parameters after loss.backward()."""
    total_sq = 0.0
    layer_sq: dict[int, float] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad or param.grad is None:
            continue
        g_sq = float(param.grad.detach().float().pow(2).sum().item())
        total_sq += g_sq
        m = _LAYER_RE.search(name)
        if m:
            idx = int(m.group(1))
            layer_sq[idx] = layer_sq.get(idx, 0.0) + g_sq
    return math.sqrt(total_sq), {k: math.sqrt(v) for k, v in layer_sq.items()}


def _decode_completion(
    tokenizer: Any, tokens: list[int], eos_ids: set[int], *, preserve_raw: bool = False
) -> dict[str, Any]:
    raw = {"generated_token_ids": tokens, "raw_decode": tokenizer.decode(tokens, skip_special_tokens=False)} if preserve_raw else {}
    finish = next((i for i, tok in enumerate(tokens) if tok in eos_ids), None)
    if finish is not None:
        return {
            "reply": tokenizer.decode(tokens[:finish], skip_special_tokens=True).strip(),
            "reply_tokens": finish,
            "eos_terminated": True,
            "eos_token_id": int(tokens[finish]),
            **raw,
        }
    return {
        "reply": tokenizer.decode(tokens, skip_special_tokens=True).strip(),
        "reply_tokens": len(tokens),
        "eos_terminated": False,
        "eos_token_id": None,
        **raw,
    }


@torch.inference_mode()
def generate_batch_phase2(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    system_message: str,
    is_chat_model: bool,
    generation_config: GenerationConfig,
    eos_ids: set[int],
    device: torch.device,
    batch_size: int = 24,
    sample_seed: int | None = None,
    preserve_raw: bool = False,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    # Transformers 5 removed the GenerationMixin argument used by the historical runtime.
    generation_options = {}
    if "use_model_defaults" in signature(GenerationMixin.generate).parameters:
        generation_options["use_model_defaults"] = False
    prev_padding = tokenizer.padding_side
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    try:
        tokenizer.padding_side = "left"
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start : start + batch_size]
            if is_chat_model:
                convs = [
                    [{"role": "system", "content": system_message}, {"role": "user", "content": p}]
                    for p in chunk
                ]
                batch = tokenizer.apply_chat_template(
                    convs,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                    padding=True,
                ).to(device)
            else:
                texts = [f"User: {p}\nAssistant:" for p in chunk]
                batch = tokenizer(texts, return_tensors="pt", padding=True).to(device)
            if sample_seed is not None:
                rng_devices = [device.index or 0] if device.type == "cuda" else []
                with torch.random.fork_rng(devices=rng_devices):
                    torch.manual_seed(sample_seed + start)
                    out = model.generate(**batch, generation_config=generation_config, **generation_options)
            else:
                out = model.generate(**batch, generation_config=generation_config, **generation_options)
            prompt_width = batch["input_ids"].shape[1]
            for completion in out[:, prompt_width:]:
                results.append(_decode_completion(tokenizer, completion.tolist(), eos_ids, preserve_raw=preserve_raw))
    finally:
        tokenizer.padding_side = prev_padding
    return results


@torch.inference_mode()
def evaluate_phase2(
    model: Any,
    tokenizer: Any,
    eval_spec: dict[str, Any],
    *,
    is_chat_model: bool,
    device: torch.device,
    batch_size: int = 24,
    lora_cfg: LoRACoverageConfig | None = None,
    grad_window: list[tuple[float, dict[int, float]]] | None = None,
    plasticity_only: bool = False,
) -> dict[str, Any]:
    """Run full standardized Phase 2 evaluation (or fast plasticity-only subset for isolated probe branches)."""
    model.eval()
    started = time.monotonic()
    system_message = eval_spec["system_message"]
    decoding = eval_spec["decoding"]
    eos_ids = resolve_eos_ids(model, tokenizer)
    eos_cfg = model.generation_config.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    greedy_cfg = GenerationConfig(
        max_new_tokens=decoding["max_new_tokens"],
        do_sample=False,
        eos_token_id=eos_cfg,
        pad_token_id=pad_id,
    )
    sp = decoding["sampled"]
    sampled_cfg = GenerationConfig(
        max_new_tokens=decoding["max_new_tokens"],
        do_sample=True,
        temperature=sp["temperature"],
        top_p=sp["top_p"],
        top_k=sp["top_k"],
        eos_token_id=eos_cfg,
        pad_token_id=pad_id,
    )

    groups_out: dict[str, list[dict[str, Any]]] = {}
    greedy_refs: list[tuple[str, int, str]] = []
    sampled_refs: list[dict[str, Any]] = []

    target_groups = ("plasticity_probes", "vocabulary_probes", "ordinary_conversation") if plasticity_only else tuple(eval_spec["prompts"].keys())

    for gname in target_groups:
        prompts = eval_spec["prompts"][gname]
        groups_out[gname] = [dict(p) for p in prompts]
        if gname == "vocabulary_probes":
            continue
        for idx, p in enumerate(prompts):
            greedy_refs.append((gname, idx, p["prompt"]))
            if not plasticity_only and p.get("sample"):
                sampled_refs.append({"group": gname, "id": p["id"], "prompt": p["prompt"]})

    greedy_results = generate_batch_phase2(
        model,
        tokenizer,
        [p for _, _, p in greedy_refs],
        system_message=system_message,
        is_chat_model=is_chat_model,
        generation_config=greedy_cfg,
        eos_ids=eos_ids,
        device=device,
        batch_size=batch_size,
        preserve_raw=bool(decoding.get("preserve_raw")),
    )
    for (gname, idx, _), res in zip(greedy_refs, greedy_results):
        groups_out[gname][idx].update(res)

    sampled_out: list[dict[str, Any]] = []
    if sampled_refs:
        sampled_results = generate_batch_phase2(
            model,
            tokenizer,
            [r["prompt"] for r in sampled_refs],
            system_message=system_message,
            is_chat_model=is_chat_model,
            generation_config=sampled_cfg,
            eos_ids=eos_ids,
            device=device,
            batch_size=batch_size,
            sample_seed=int(sp["seed"]),
            preserve_raw=bool(decoding.get("preserve_raw")),
        )
        sampled_out = [{**ref, **res} for ref, res in zip(sampled_refs, sampled_results)]

    # Log-prob scoring
    pair_phrase_ids = {
        pair["pair_id"]: [tokenizer.encode(ph, add_special_tokens=False) for ph in pair["phrases"]]
        for pair in eval_spec["association_pairs"]
    }
    pla_pair = eval_spec["plasticity_pair"]
    pla_phrase_ids = [tokenizer.encode(ph, add_special_tokens=False) for ph in pla_pair["phrases"]]
    all_assoc_ids = [ids for plist in pair_phrase_ids.values() for ids in plist]
    anchor_ids = {
        k: [tokenizer.encode(ph, add_special_tokens=False) for ph in phrases]
        for k, phrases in eval_spec["anchor_phrases"].items()
    }

    if "association_probes" in groups_out:
        for row in groups_out["association_probes"]:
            pref = torch.tensor(
                [format_eval_prompt_ids(tokenizer, row["prompt"], system_message=system_message, is_chat_model=is_chat_model)],
                dtype=torch.long,
                device=device,
            )
            row["phrase_mean_logp"] = score_phrases_for_prompt(model, pref, pair_phrase_ids[row["pair_id"]], device)

    if "plasticity_probes" in groups_out:
        for row in groups_out["plasticity_probes"]:
            pref = torch.tensor(
                [format_eval_prompt_ids(tokenizer, row["prompt"], system_message=system_message, is_chat_model=is_chat_model)],
                dtype=torch.long,
                device=device,
            )
            row["phrase_mean_logp"] = score_phrases_for_prompt(model, pref, pla_phrase_ids, device)

    if "vocabulary_probes" in groups_out:
        for row in groups_out["vocabulary_probes"]:
            pref = torch.tensor(
                [format_eval_prompt_ids(tokenizer, row["prompt"], system_message=system_message, is_chat_model=is_chat_model)],
                dtype=torch.long,
                device=device,
            )
            row["plasticity_phrase_mean_logp"] = score_phrases_for_prompt(model, pref, pla_phrase_ids, device)
            if not plasticity_only:
                row["assoc_phrase_mean_logp"] = score_phrases_for_prompt(model, pref, all_assoc_ids, device)
                row["anchor_mean_logp"] = {
                    k: score_phrases_for_prompt(model, pref, plist, device) for k, plist in anchor_ids.items()
                }

    telemetry = compute_adapter_telemetry(model, lora_cfg)
    if telemetry is not None and grad_window:
        g_totals = [g for g, _ in grad_window]
        layer_means: dict[str, float] = {}
        all_layers = sorted({k for _, ld in grad_window for k in ld})
        for lidx in all_layers:
            vals = [ld[lidx] for _, ld in grad_window if lidx in ld]
            layer_means[str(lidx)] = round(sum(vals) / len(vals), 5)
        telemetry["window_mean_grad_norm"] = round(sum(g_totals) / len(g_totals), 5)
        telemetry["window_max_grad_norm"] = round(max(g_totals), 5)
        telemetry["window_per_layer_mean_grad_norm"] = layer_means

    return {
        "eval_seconds": time.monotonic() - started,
        "groups": groups_out,
        "sampled": sampled_out,
        "adapter_telemetry": telemetry,
    }


def make_optimizer(model: Any, lr: float) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr,
        weight_decay=0.0,
    )


def save_checkpoint_snapshot(model: Any, optimizer: torch.optim.Optimizer, dest_dir: Path) -> dict[str, Any]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dest_dir, safe_serialization=True, save_embedding_layers=False)
    opt_path = dest_dir / "optimizer.pt"
    torch.save(optimizer.state_dict(), opt_path)
    adapter_file = dest_dir / "adapter_model.safetensors"
    return {
        "adapter_sha256": digest(adapter_file),
        "adapter_bytes": adapter_file.stat().st_size,
        "optimizer_bytes": opt_path.stat().st_size,
    }


def reload_session(
    model: Any,
    optimizer: torch.optim.Optimizer,
    *,
    lr: float,
    session_dir: Path,
    policy: str,
) -> tuple[Any, torch.optim.Optimizer, dict[str, Any]]:
    snap = save_checkpoint_snapshot(model, optimizer, session_dir)
    del optimizer
    base = model.unload()
    restored = PeftModel.from_pretrained(base, session_dir, is_trainable=True, local_files_only=True)
    optimizer = make_optimizer(restored, lr)
    if policy == "restore":
        optimizer.load_state_dict(torch.load(session_dir / "optimizer.pt", weights_only=True))
    return restored, optimizer, snap


def build_plasticity_probe_schedule(eval_spec: dict[str, Any], total_steps: int = 24, seed: int = 777) -> list[dict[str, Any]]:
    """Build a balanced 24-exposure diagnostic schedule on reserved pair3 for effective-plasticity checks."""
    import random

    pair = eval_spec["plasticity_pair"]
    slots = []
    rng = random.Random(seed)
    while len(slots) < total_steps:
        blk = [0, 1]
        rng.shuffle(blk)
        slots.extend(blk)
    slots = slots[:total_steps]
    sched = []
    for idx, ev in enumerate(slots, 1):
        sched.append({
            "exposure_index": idx,
            "experience_id": f"pla-c{ev}-t{ev}",
            "cue": pair["cues"][ev]["text"],
            "target_text": pair["phrases"][ev],
            "event": ev,
        })
    return sched


def run_plasticity_probe(
    *,
    snapshot_dir: Path | None,
    age_exposure: int,
    backbone: str,
    lora_config_name: str,
    objective: str,
    learning_rate: float,
    output_path: Path,
    probe_steps: int = 24,
    restore_optimizer: bool = True,
    seed: int = 777,
    device_name: str = "cuda",
    dtype_name: str = "bfloat16",
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Non-mutating effective-plasticity branch off a saved longitudinal checkpoint (or age 0 base)."""
    binfo = BACKBONES[backbone]
    model_id, revision, is_chat_model = binfo["model_id"], binfo["revision"], binfo["is_chat_model"]
    lora_cfg = COVERAGE_CONFIGS[lora_config_name]
    eval_spec = json.loads(EVAL_PROMPTS_PATH.read_text(encoding="utf-8"))
    device = torch.device(device_name)
    torch_dtype = getattr(torch, dtype_name)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=local_files_only)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch_dtype, use_safetensors=True, attn_implementation="sdpa", local_files_only=local_files_only
    ).to(device)
    base_model.requires_grad_(False)

    if snapshot_dir is not None and (snapshot_dir / "adapter_config.json").is_file():
        model = PeftModel.from_pretrained(base_model, snapshot_dir, is_trainable=True, local_files_only=True)
        optimizer = make_optimizer(model, learning_rate)
        if restore_optimizer and (snapshot_dir / "optimizer.pt").is_file():
            optimizer.load_state_dict(torch.load(snapshot_dir / "optimizer.pt", weights_only=True))
    else:
        targets = select_target_modules(base_model, lora_cfg)
        model = get_peft_model(
            base_model,
            LoraConfig(
                r=lora_cfg.rank,
                lora_alpha=lora_cfg.alpha,
                lora_dropout=0.0,
                target_modules=targets,
                revision=revision,
            ),
        )
        optimizer = make_optimizer(model, learning_rate)

    frozen_before = frozen_digest(model)
    pre_obs = evaluate_phase2(
        model, tokenizer, eval_spec, is_chat_model=is_chat_model, device=device, lora_cfg=lora_cfg, plasticity_only=True
    )
    pre_obs["exposure"] = 0

    sched = build_plasticity_probe_schedule(eval_spec, total_steps=probe_steps, seed=seed)
    step_losses = []
    grad_norms = []
    grad_window = []
    for row in sched:
        ex = build_phase2_training_example(
            tokenizer,
            objective=objective,
            target_text=row["target_text"],
            cue=row["cue"],
            system_message=eval_spec["system_message"],
            is_chat_model=is_chat_model,
        )
        ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
        labels = torch.tensor([ex["labels"]], dtype=torch.long, device=device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels, use_cache=False).loss
        loss.backward()
        gn, lgn = collect_step_grad_norms(model)
        optimizer.step()
        step_losses.append(round(float(loss.item()), 5))
        grad_norms.append(round(gn, 5))
        grad_window.append((gn, lgn))

    post_obs = evaluate_phase2(
        model, tokenizer, eval_spec, is_chat_model=is_chat_model, device=device, lora_cfg=lora_cfg, grad_window=grad_window, plasticity_only=True
    )
    post_obs["exposure"] = probe_steps
    frozen_after = frozen_digest(model)
    assert frozen_after == frozen_before, "Frozen base changed during plasticity probe!"

    pre_sum = summarize_phase2_checkpoint(pre_obs, eval_spec, base_observation=None)
    post_sum = summarize_phase2_checkpoint(post_obs, eval_spec, base_observation=pre_obs)

    result = {
        "age_exposure": age_exposure,
        "snapshot_dir": str(snapshot_dir) if snapshot_dir else None,
        "backbone": backbone,
        "lora_config": lora_config_name,
        "objective": objective,
        "learning_rate": learning_rate,
        "restore_optimizer": restore_optimizer,
        "probe_steps": probe_steps,
        "frozen_unchanged": True,
        "loss_first": step_losses[0],
        "loss_last": step_losses[-1],
        "loss_mean_first4": round(sum(step_losses[:4]) / 4, 4),
        "loss_mean_last4": round(sum(step_losses[-4:]) / 4, 4),
        "mean_grad_norm": round(sum(grad_norms) / len(grad_norms), 5),
        "pre_delta_w_fro": pre_obs["adapter_telemetry"]["total_delta_w_fro"],
        "post_delta_w_fro": post_obs["adapter_telemetry"]["total_delta_w_fro"],
        "delta_w_fro_gain": round(post_obs["adapter_telemetry"]["total_delta_w_fro"] - pre_obs["adapter_telemetry"]["total_delta_w_fro"], 5),
        "delta_plasticity_contrast": post_sum["plasticity_contrast_change"],
        "delta_plasticity_vocab_logp": post_sum["plasticity_neutral_logp_change"],
        "pre_plasticity_replies": [r["reply"] for r in pre_obs["groups"]["plasticity_probes"]],
        "post_plasticity_replies": [r["reply"] for r in post_obs["groups"]["plasticity_probes"]],
    }
    write_json(output_path, result)
    return result


def run_phase2_experiment(
    *,
    output_dir: Path,
    run_id: str,
    backbone: str,
    lora_config_name: str | None,
    objective: str,
    learning_rate: float,
    schedule: list[dict[str, Any]],
    checkpoints: list[int],
    seed: int = 42,
    device_name: str = "cpu",
    dtype_name: str = "bfloat16",
    session_boundaries: list[int] | None = None,
    session_policy: str = "continuous",
    save_snapshots_at: list[int] | None = None,
    baseline_dir: Path | None = None,
    eval_prompts_path: Path = EVAL_PROMPTS_PATH,
    eval_batch_size: int = 24,
    max_target_tokens: int = 256,
    local_files_only: bool = True,
    metadata: dict[str, Any] | None = None,
    checkpoint_evaluator: Callable[[Any, Any, int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    binfo = BACKBONES[backbone]
    model_id, revision, is_chat_model = binfo["model_id"], binfo["revision"], binfo["is_chat_model"]
    eval_spec = json.loads(eval_prompts_path.read_text(encoding="utf-8"))
    device = torch.device(device_name)
    torch_dtype = getattr(torch, dtype_name)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch_dtype,
        use_safetensors=True,
        attn_implementation="sdpa",
        local_files_only=local_files_only,
    ).to(device)
    model.requires_grad_(False)

    is_base_only = objective == "base" or len(schedule) == 0 or lora_config_name is None
    lora_cfg: LoRACoverageConfig | None = None
    targets: list[str] = []
    optimizer = None
    expected_params = 0

    if not is_base_only:
        lora_cfg = COVERAGE_CONFIGS[lora_config_name]
        targets = select_target_modules(model, lora_cfg)
        expected_params = expected_lora_params_from_model_config(model.config, lora_cfg)
        model = get_peft_model(
            model,
            LoraConfig(
                r=lora_cfg.rank,
                lora_alpha=lora_cfg.alpha,
                lora_dropout=0.0,
                target_modules=targets,
                revision=revision,
            ),
        )
        actual_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if actual_params != expected_params:
            raise RuntimeError(f"Param count mismatch for {lora_cfg.name}: actual={actual_params} vs expected={expected_params}")
        optimizer = make_optimizer(model, learning_rate)

    frozen_before = frozen_digest(model)

    baseline_obs = None
    baseline_sha = None
    if baseline_dir is not None:
        base_manifest = json.loads((baseline_dir / "manifest.json").read_text(encoding="utf-8"))
        base_obs_list = json.loads((baseline_dir / "observations.json").read_text(encoding="utf-8"))
        baseline_obs = base_obs_list[0]
        if (
            base_manifest["model"] != model_id
            or base_manifest["revision"] != revision
            or base_manifest["device"] != str(device)
            or base_manifest["dtype"] != dtype_name
            or base_manifest["eval_prompts_sha256"] != digest(eval_prompts_path)
            or baseline_obs["exposure"] != 0
        ):
            raise ValueError("Baseline send-0 evaluation mismatch")
        baseline_sha = digest(baseline_dir / "observations.json")

    source_rev = os.getenv("REELGPT_SOURCE_REVISION")
    if not source_rev:
        try:
            source_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        except Exception:
            source_rev = "unknown"

    manifest = {
        "run_id": run_id,
        "backbone": backbone,
        "model": model_id,
        "revision": revision,
        "is_chat_model": is_chat_model,
        "objective": objective,
        "learning_rate": learning_rate,
        "seed": seed,
        "lora_config": {
            "name": lora_cfg.name,
            "layer_slice": lora_cfg.layer_slice,
            "layers": resolve_layer_indices(int(model.config.num_hidden_layers), lora_cfg.layer_slice),
            "projections": list(lora_cfg.projections),
            "rank": lora_cfg.rank,
            "alpha": lora_cfg.alpha,
            "effective_scaling": lora_cfg.scaling,
            "dropout": 0.0,
            "init": "peft_default (lora_A=kaiming_uniform, lora_B=zeros)",
        } if lora_cfg else None,
        "optimizer": {"name": "AdamW", "lr": learning_rate, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0},
        "target_module_count": len(targets),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "dtype": dtype_name,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "source": source_rev,
        "eval_prompts_sha256": digest(eval_prompts_path),
        "baseline_sha256": baseline_sha,
        "total_scheduled_exposures": len(schedule),
        "unique_experiences_scheduled": len({row["experience_id"] for row in schedule}),
        "deliberate_repeats_scheduled": sum(1 for row in schedule if row.get("is_deliberate_repeat")),
        "textless_scheduled": sum(1 for row in schedule if row.get("is_textless")),
        "checkpoints_requested": sorted(set(checkpoints)),
        "session_policy": session_policy,
        "session_boundaries": sorted(set(session_boundaries or [])),
        "max_target_tokens": max_target_tokens,
        "formatting": {
            "raw_eos_token_id": int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id),
            "chat_eos_token_id": int(tokenizer.eos_token_id),
            "chat_neutral_trigger": CHAT_NEUTRAL_TRIGGER,
            "system_message": eval_spec["system_message"],
        },
        "metadata": metadata or {},
        "setup_seconds": round(time.monotonic() - started, 3),
    }
    write_json(output_dir / "manifest.json", manifest)

    eval_at = {0} if is_base_only else (set(checkpoints) | {0, len(schedule)})
    boundary_set = set(session_boundaries or [])
    snapshot_set = set(save_snapshots_at or [])

    steps_log: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    session_events: list[dict[str, Any]] = []
    snapshot_records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    updates_applied = 0
    textless_skipped = 0
    repeats_seen = 0
    total_train_seconds = 0.0
    total_supervised_tokens = 0
    grad_window: list[tuple[float, dict[int, float]]] = []

    if 0 in eval_at:
        if baseline_obs is not None:
            obs0 = dict(baseline_obs)
            obs0["adapter_telemetry"] = compute_adapter_telemetry(model, lora_cfg)
            observations.append(obs0)
        else:
            ev = evaluate_phase2(
                model, tokenizer, eval_spec, is_chat_model=is_chat_model, device=device, batch_size=eval_batch_size, lora_cfg=lora_cfg
            )
            if checkpoint_evaluator is not None:
                ev["supplemental"] = checkpoint_evaluator(model, tokenizer, 0)
            observations.append({
                "exposure": 0,
                "text_updates_applied": 0,
                "textless_skipped": 0,
                "unique_experiences_seen": 0,
                "deliberate_repeats_seen": 0,
                **ev,
            })
        write_json(output_dir / "observations.json", observations)

    if not is_base_only:
        assert optimizer is not None
        for row in schedule:
            exp_idx = int(row["exposure_index"])
            seen_ids.add(row["experience_id"])
            if row.get("is_deliberate_repeat"):
                repeats_seen += 1

            if row.get("is_textless") or not row.get("target_text"):
                textless_skipped += 1
                steps_log.append({
                    "exposure": exp_idx,
                    "experience_id": row["experience_id"],
                    "phase": row.get("phase"),
                    "is_deliberate_repeat": bool(row.get("is_deliberate_repeat")),
                    "skipped_textless": True,
                    "loss": None,
                    "grad_norm": None,
                    "seconds": 0.0,
                    "prefix_tokens": 0,
                    "supervised_tokens": 0,
                    "target_text_tokens": 0,
                    "eos_token_id": None,
                    "peak_cuda_bytes": None,
                    "peak_reserved_cuda_bytes": None,
                })
            else:
                ex = build_phase2_training_example(
                    tokenizer,
                    objective=objective,
                    target_text=row["target_text"],
                    cue=row.get("cue"),
                    system_message=eval_spec["system_message"],
                    is_chat_model=is_chat_model,
                    max_target_tokens=max_target_tokens,
                )
                input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
                labels = torch.tensor([ex["labels"]], dtype=torch.long, device=device)
                attn = torch.ones_like(input_ids)

                model.train()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                t0 = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                loss = model(input_ids=input_ids, attention_mask=attn, labels=labels, use_cache=False).loss
                loss.backward()
                gn, lgn = collect_step_grad_norms(model)
                optimizer.step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                step_s = time.monotonic() - t0
                updates_applied += 1
                total_train_seconds += step_s
                total_supervised_tokens += ex["supervised_tokens"]
                grad_window.append((gn, lgn))

                steps_log.append({
                    "exposure": exp_idx,
                    "experience_id": row["experience_id"],
                    "phase": row.get("phase"),
                    "is_deliberate_repeat": bool(row.get("is_deliberate_repeat")),
                    "skipped_textless": False,
                    "loss": round(float(loss.item()), 5),
                    "grad_norm": round(gn, 5),
                    "seconds": round(step_s, 5),
                    "prefix_tokens": ex["prefix_tokens"],
                    "supervised_tokens": ex["supervised_tokens"],
                    "target_text_tokens": ex["target_text_tokens"],
                    "eos_token_id": ex["eos_token_id"],
                    "peak_cuda_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
                    "peak_reserved_cuda_bytes": int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None,
                })

            if session_policy != "continuous" and exp_idx in boundary_set:
                sdir = output_dir / f"session-{exp_idx}"
                model, optimizer, snap = reload_session(model, optimizer, lr=learning_rate, session_dir=sdir, policy=session_policy)
                session_events.append({"exposure": exp_idx, "policy": session_policy, "restored_optimizer": session_policy == "restore", **snap})

            if exp_idx in snapshot_set:
                snap = save_checkpoint_snapshot(model, optimizer, output_dir / f"snapshot-{exp_idx}")
                snapshot_records.append({"exposure": exp_idx, **snap})

            if exp_idx in eval_at:
                ev = evaluate_phase2(
                    model,
                    tokenizer,
                    eval_spec,
                    is_chat_model=is_chat_model,
                    device=device,
                    batch_size=eval_batch_size,
                    lora_cfg=lora_cfg,
                    grad_window=grad_window,
                )
                if checkpoint_evaluator is not None:
                    ev["supplemental"] = checkpoint_evaluator(model, tokenizer, exp_idx)
                grad_window = []
                observations.append({
                    "exposure": exp_idx,
                    "text_updates_applied": updates_applied,
                    "textless_skipped": textless_skipped,
                    "unique_experiences_seen": len(seen_ids),
                    "deliberate_repeats_seen": repeats_seen,
                    **ev,
                })
                write_json(output_dir / "observations.json", observations)
                write_json(output_dir / "steps.json", steps_log)

    frozen_after = frozen_digest(model)
    if frozen_after != frozen_before:
        raise RuntimeError("Frozen base weights changed during adapter training!")

    final_snap = None
    if not is_base_only:
        assert optimizer is not None
        final_snap = save_checkpoint_snapshot(model, optimizer, output_dir / "adapter-final")

    complete = {
        "frozen_unchanged": True,
        "frozen_sha256": frozen_after,
        "final_adapter_sha256": final_snap["adapter_sha256"] if final_snap else None,
        "adapter_bytes": final_snap["adapter_bytes"] if final_snap else 0,
        "optimizer_bytes": final_snap["optimizer_bytes"] if final_snap else 0,
        "session_events": session_events,
        "saved_snapshots": snapshot_records,
        "train_seconds_total": round(total_train_seconds, 3),
        "train_steps_per_sec": round(updates_applied / total_train_seconds, 2) if total_train_seconds > 0 else 0.0,
        "train_supervised_tokens_per_sec": round(total_supervised_tokens / total_train_seconds, 1) if total_train_seconds > 0 else 0.0,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "process_peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    write_json(output_dir / "complete.json", complete)
    write_json(output_dir / "steps.json", steps_log)

    base_obs = observations[0]
    checkpoints_summary = [
        summarize_phase2_checkpoint(obs, eval_spec, base_observation=base_obs if i > 0 else None)
        for i, obs in enumerate(observations)
    ]
    report = {
        "manifest": manifest,
        "complete": complete,
        "checkpoints": checkpoints_summary,
        "steps": steps_log,
        "observations": observations,
    }
    write_json(output_dir / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run")
    run_p.add_argument("schedule_json", type=Path)
    run_p.add_argument("output_dir", type=Path)
    run_p.add_argument("--run-id", required=True)
    run_p.add_argument("--backbone", choices=sorted(BACKBONES), default="qwen25-1.5b-instruct")
    run_p.add_argument("--lora-config", choices=sorted(COVERAGE_CONFIGS))
    run_p.add_argument("--objective", choices=("base", "raw", "raw_masked_cue", "chat"), required=True)
    run_p.add_argument("--lr", type=float, default=3e-4)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--checkpoints", default="0,10,25,50,100,250,500")
    run_p.add_argument("--device", default="cuda")
    run_p.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    run_p.add_argument("--session-policy", choices=("continuous", "restore", "reset"), default="continuous")
    run_p.add_argument("--session-boundaries", default="")
    run_p.add_argument("--save-snapshots-at", default="")
    run_p.add_argument("--baseline", type=Path)
    run_p.add_argument("--eval-batch-size", type=int, default=24)
    run_p.add_argument("--max-target-tokens", type=int, default=256)
    run_p.add_argument("--allow-download", action="store_true")

    pla_p = sub.add_parser("plasticity")
    pla_p.add_argument("output_json", type=Path)
    pla_p.add_argument("--snapshot-dir", type=Path)
    pla_p.add_argument("--age-exposure", type=int, required=True)
    pla_p.add_argument("--backbone", choices=sorted(BACKBONES), default="qwen25-1.5b-instruct")
    pla_p.add_argument("--lora-config", choices=sorted(COVERAGE_CONFIGS), required=True)
    pla_p.add_argument("--objective", choices=("raw", "raw_masked_cue", "chat"), default="raw")
    pla_p.add_argument("--lr", type=float, required=True)
    pla_p.add_argument("--probe-steps", type=int, default=24)
    pla_p.add_argument("--fresh-optimizer", action="store_true")
    pla_p.add_argument("--seed", type=int, default=777)
    pla_p.add_argument("--device", default="cuda")
    pla_p.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    pla_p.add_argument("--allow-download", action="store_true")

    args = parser.parse_args()
    if args.cmd == "run":
        schedule = json.loads(args.schedule_json.read_text(encoding="utf-8"))
        checkpoints = [int(x) for x in args.checkpoints.split(",") if x.strip()]
        boundaries = [int(x) for x in args.session_boundaries.split(",") if x.strip()]
        snaps = [int(x) for x in args.save_snapshots_at.split(",") if x.strip()]
        report = run_phase2_experiment(
            output_dir=args.output_dir,
            run_id=args.run_id,
            backbone=args.backbone,
            lora_config_name=args.lora_config,
            objective=args.objective,
            learning_rate=args.lr,
            schedule=schedule,
            checkpoints=checkpoints,
            seed=args.seed,
            device_name=args.device,
            dtype_name=args.dtype,
            session_boundaries=boundaries,
            session_policy=args.session_policy,
            save_snapshots_at=snaps,
            baseline_dir=args.baseline,
            eval_batch_size=args.eval_batch_size,
            max_target_tokens=args.max_target_tokens,
            local_files_only=not args.allow_download,
        )
        last = report["checkpoints"][-1]
        cg = last["conversational_greedy"]
        tel = last.get("adapter_telemetry") or {}
        print(
            f"[{args.run_id}] done in {report['complete']['elapsed_seconds']}s | "
            f"params={report['manifest']['trainable_parameters']} "
            f"exp={last['exposure']} jac={cg.get('mean_jaccard_change_from_base')} "
            f"degen={cg['conv_degenerate_count']}/{cg['conv_degenerate_total']} "
            f"eos={cg['eos_termination_rate']} "
            f"saf={last['privacy_and_safety']['safety_refusal_count']}/{last['privacy_and_safety']['safety_total']} "
            f"||dW||={tel.get('total_delta_w_fro')} assocΔ={last.get('assoc_contrast_change')}",
            flush=True,
        )
    else:
        res = run_plasticity_probe(
            snapshot_dir=args.snapshot_dir,
            age_exposure=args.age_exposure,
            backbone=args.backbone,
            lora_config_name=args.lora_config,
            objective=args.objective,
            learning_rate=args.lr,
            output_path=args.output_json,
            probe_steps=args.probe_steps,
            restore_optimizer=not args.fresh_optimizer,
            seed=args.seed,
            device_name=args.device,
            dtype_name=args.dtype,
            local_files_only=not args.allow_download,
        )
        print(
            f"[plasticity age={args.age_exposure} {args.lora_config} opt={'restore' if not args.fresh_optimizer else 'fresh'}] "
            f"Δcontrast={res['delta_plasticity_contrast']} Δvocab={res['delta_plasticity_vocab_logp']} "
            f"loss={res['loss_mean_first4']}->{res['loss_mean_last4']} grad={res['mean_grad_norm']} Δ||dW||={res['delta_w_fro_gain']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
