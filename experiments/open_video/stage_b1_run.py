"""Execute Open Video Stage B.1: B5b GC recovery smoke, 16 fresh architecture runs, and 19-state evaluation."""

import argparse
import gc
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoProcessor, GenerationConfig

from experiments.gemma.e01.prepare import verify_metadata
from experiments.gemma.e01.run import GemmaChatTokenizer
from experiments.gemma.validate import (
    adapter_digest, check_trainables, conversation, json_digest, load_foundation, memory,
    negative_checks, probe_logits, read_json, save_state, snapshot, sync_time, verify_checkpoint,
)
from experiments.longitudinal.train_eval import resolve_eos_ids
from experiments.open_video.stage_a_run import score_nll_chunked
from experiments.open_video.stage_a2_prepare import PROBES
from experiments.open_video.stage_b1_prepare import validate_inputs
from experiments.phase2.train_eval import generate_batch_phase2, make_optimizer
from reelgpt.gemma_loss import gemma_causal_loss
from reelgpt.run import digest, write_json
from reelgpt.train import frozen_digest

SMOKE = ("smoke-reference", "smoke-save", "smoke-resume")
MODES = ("smoke-reference", "smoke-save", "train-all", "evaluate")
ATTN_PROJS = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})
MLP_PROJS = frozenset({"gate_proj", "up_proj", "down_proj"})
TEXT_LAYER_RE = re.compile(r"^base_model\.model\.model\.language_model\.layers\.(\d+)\.(self_attn|mlp)\.([a-z_]+)\.lora_[AB]\.default\.weight$")


def inject_stage_b1_adapter(base, arm_spec: dict, revision: str):
    """Explicitly scope LoRA to text self_attn/mlp linear modules; strictly freeze PLE/vision/audio."""
    language_model = base.model.language_model
    config = language_model.config
    modules = dict(base.named_modules())
    targets = []
    expected_parameters = 0

    for layer in arm_spec["layers"]:
        for proj in arm_spec["projections"]:
            if proj in ATTN_PROJS:
                block = "self_attn"
            elif proj in MLP_PROJS:
                block = "mlp"
            else:
                raise ValueError(f"Unsupported projection in Stage B.1: {proj}")
            name = f"model.language_model.layers.{layer}.{block}.{proj}"
            mod = modules.get(name)
            if mod is None:
                # Gemma 4 E2B layers 15-34 are KV-shared and do not have k_proj or v_proj.
                if proj in ("k_proj", "v_proj") and layer >= (config.num_hidden_layers - config.num_kv_shared_layers):
                    continue
                raise ValueError(f"Missing expected text linear module: {name}")
            if not isinstance(mod, torch.nn.Linear):
                raise ValueError(f"Target module is not nn.Linear: {name} ({type(mod)})")
            targets.append(name)
            expected_parameters += arm_spec["rank"] * (mod.in_features + mod.out_features)

    if len(targets) != arm_spec["modules_targeted"]:
        raise ValueError(f"Module target count mismatch: got {len(targets)}, expected {arm_spec['modules_targeted']}")
    if expected_parameters != arm_spec["trainable_params"]:
        raise ValueError(f"Trainable param mismatch: got {expected_parameters}, expected {arm_spec['trainable_params']}")
    if any("per_layer" in t or "vision" in t or "audio" in t for t in targets):
        raise ValueError(f"Forbidden PLE or multimodal target detected: {targets}")

    model = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM",
        r=arm_spec["rank"],
        lora_alpha=arm_spec["alpha"],
        lora_dropout=arm_spec["dropout"],
        target_modules=targets,
        bias="none",
        init_lora_weights=True,
        revision=revision,
    ))
    names = verify_stage_b1_trainables(model, arm_spec)
    return model, names, {
        "target_modules": targets,
        "modules_targeted": len(targets),
        "expected_trainable_parameters": expected_parameters,
        "layer_types": [config.layer_types[i] for i in arm_spec["layers"]],
        "kv_shared_layers": config.num_kv_shared_layers,
        "unintended_ple_modules": 0,
        "unintended_multimodal_modules": 0,
    }


def verify_stage_b1_trainables(model, arm_spec: dict) -> list[str]:
    names = check_trainables(model, arm_spec["trainable_params"])
    if len(names) != arm_spec["adamw_slots"]:
        raise ValueError(f"AdamW slot count mismatch: {len(names)} vs {arm_spec['adamw_slots']}")
    allowed_layers = set(arm_spec["layers"])
    allowed_projs = set(arm_spec["projections"])
    for name in names:
        if "per_layer" in name or "vision" in name or "audio" in name or "embed" in name:
            raise ValueError(f"Forbidden trainable parameter leak: {name}")
        m = TEXT_LAYER_RE.match(name)
        if not m:
            raise ValueError(f"Trainable parameter outside text layer self_attn/mlp: {name}")
        if int(m.group(1)) not in allowed_layers or m.group(3) not in allowed_projs:
            raise ValueError(f"Trainable parameter outside arm scope: {name}")
    return names


def enable_gc_if_required(model, base, arm_spec: dict) -> None:
    if arm_spec["gradient_checkpointing"]:
        # Call gradient_checkpointing_enable FIRST; transformers>=5.x registers input-require-grads
        # hooks inside gradient_checkpointing_enable, so only call enable_input_require_grads if absent.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if not getattr(base, "_require_grads_hooks", None):
            model.enable_input_require_grads()


def unload_clean_b1(model, base_frozen: str):
    unloaded = model.unload()
    unloaded.gradient_checkpointing_disable()
    unloaded.disable_input_require_grads()
    if hasattr(unloaded, "peft_config"):
        delattr(unloaded, "peft_config")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if frozen_digest(unloaded) != base_frozen:
        raise ValueError("Frozen foundation digest changed after unloading adapter")
    if any(p.requires_grad for p in unloaded.parameters()):
        raise ValueError("Trainable parameter leaked onto base after unload")
    if len(unloaded.get_input_embeddings()._forward_hooks) != 0:
        raise ValueError("Input-embedding forward hook leaked after GC unload")
    if unloaded.is_gradient_checkpointing:
        raise ValueError("Gradient checkpointing remained active after unload")
    return unloaded


def contract_for(payload, manifest, run_id, seed, examples, *, arm, arm_spec, parent_step=None):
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
        "slug": arm_spec["slug"],
        "rank": arm_spec["rank"],
        "alpha": arm_spec["alpha"],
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


def stage_a2_b0_contract(manifest, seed):
    b0 = manifest["stage_a2_baseline"]
    protocol = manifest["protocol"]
    return {
        "experiment": b0["source_experiment"],
        "source_revision": b0["source_revision"],
        "manifest_sha256": b0["stage_a2_manifest_sha256"],
        "model_revision": manifest["foundation"]["revision"],
        "dtype": "bfloat16",
        "attention": "eager",
        "loss_path": protocol["loss"],
        "chunk_tokens": protocol["chunk_tokens"],
        "arm": "A",
        "seed": seed,
        "run_id": f"open-video-stage-a2-arm-a-s{seed}",
        "parent_step": b0["b0_checkpoint_parent_step"],
        "tokens_sha256": b0["stage_a2_arm_a_tokens_sha256"],
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "deterministic": True,
        "tf32": False,
        "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    }


def smoke_subset(examples, count=4):
    rank = sorted(range(len(examples)), key=lambda i: (-len(examples[i]["input_ids"]), i))
    selected = sorted(rank[:count])
    return selected, [examples[i] for i in selected]


def run_smoke_mode(base, mode, payload, out, manifest, stream_examples):
    protocol = manifest["protocol"]
    smoke_cfg = protocol["smoke"]
    arm = smoke_cfg["arm"]
    arm_spec = protocol["arms"][arm]
    seed = smoke_cfg["seed"]
    chunk_tokens = protocol["chunk_tokens"]
    selected, examples = smoke_subset(stream_examples, smoke_cfg["windows"])
    total, cut = len(examples), smoke_cfg["cut"]
    binding = contract_for(
        payload, manifest, "smoke-b5b", seed, examples,
        arm=arm, arm_spec=arm_spec, parent_step=None,
    )
    checkpoint = out / f"smoke-checkpoint-{cut}"
    resumed = mode == "smoke-resume"
    base_frozen = frozen_digest(base)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if resumed:
        verify_checkpoint(checkpoint, binding, cut)
        model = PeftModel.from_pretrained(base, checkpoint, is_trainable=True, local_files_only=True)
        names = verify_stage_b1_trainables(model, arm_spec)
        targets = None
    else:
        model, names, targets = inject_stage_b1_adapter(base, arm_spec, binding["model_revision"])
        if any(p.count_nonzero().item() for name, p in model.named_parameters() if ".lora_B." in name):
            raise ValueError("Initial smoke adapter contribution differs from zero")
    enable_gc_if_required(model, base, arm_spec)
    optimizer = make_optimizer(model, protocol["learning_rate"])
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
            raise ValueError(f"Non-finite B5b smoke loss at step {offset + 1}")
        steps.append({
            "step": offset + 1,
            "source_exposure": selected[offset] + 1,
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
        raise ValueError("Frozen foundation parameters changed during B5b smoke")
    if mode == "smoke-save":
        save_state(model, optimizer, checkpoint, binding, cut)
    final_snap = snapshot(model, optimizer, examples)
    del optimizer
    unloaded = unload_clean_b1(model, base_frozen)
    write_json(out / f"{mode}.json", {
        "contract": binding,
        "pid": os.getpid(),
        "arm": arm,
        "trainable_names_count": len(names),
        "trainable_names_sha256": json_digest(names),
        "targets_summary": None if targets is None else {k: v for k, v in targets.items() if k != "target_modules"},
        "selected_exposures": [s + 1 for s in selected],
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
    arm_spec = protocol["arms"][protocol["smoke"]["arm"]]
    limit = protocol["smoke"]["peak_reserved_limit_gib"] * 1024**3

    def points(row):
        return [(p["step"], p["source_exposure"], p["loss"], p["tokens"]) for p in row["steps"]]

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
            and resumed["initial"]["optimizer"]["slots"] == arm_spec["adamw_slots"]
        ),
        "adamw_slots_and_step_end": (
            resumed["final"]["optimizer"]["steps"] == [total]
            and resumed["final"]["optimizer"]["slots"] == arm_spec["adamw_slots"]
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
        raise ValueError(f"Stage B.1 B5b GC recovery smoke gate failed: {checks}")


def run_fresh_arm(base, base_frozen, payload, out, manifest, arm, seed, examples):
    """Train one fresh independent LoRA architecture trajectory across all 32 Food/cooking exposures."""
    protocol = manifest["protocol"]
    arm_spec = protocol["arms"][arm]
    chunk_tokens = protocol["chunk_tokens"]
    run_id = f"{arm.lower()}-s{seed}"
    canonical_id = f"open-video-stage-b1-{run_id}"
    print(
        f"Training {run_id} ({arm_spec['slug']}, params={arm_spec['trainable_params']:,}, "
        f"gc={arm_spec['gradient_checkpointing']}, {len(examples)} exposures)",
        flush=True,
    )

    base_logits = probe_logits(base, examples)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, names, targets = inject_stage_b1_adapter(base, arm_spec, manifest["foundation"]["revision"])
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

    arm_dir = out / run_id
    arm_dir.mkdir()
    c0 = contract_for(payload, manifest, canonical_id, seed, examples, arm=arm, arm_spec=arm_spec, parent_step=None)
    save_state(model, optimizer, arm_dir / "step-0", c0, 0)
    parent_step = 0
    checkpoint_digests = {"0": digest(arm_dir / "step-0" / "manifest.json")}
    checkpoint_snaps = {"0": initial}

    steps = []
    exposure_order = manifest["stream"]["exposure_order"]
    allow_unstable = arm in set(protocol.get("allow_arm_numerical_instability_stop", []))
    unstable_failure = None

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
        params_finite = all(torch.isfinite(p).all().item() for p in model.parameters() if p.requires_grad)
        del loss, tensors

        if not math.isfinite(nll) or not params_finite:
            msg = f"Numerical instability in {run_id} at exposure {ordinal}: loss={nll}, params_finite={params_finite}"
            if allow_unstable:
                print(f"WARNING: {msg} — stopping {run_id} without altering learning rate.", flush=True)
                unstable_failure = {
                    "failed_step": ordinal,
                    "experience_id": exposure_order[ordinal - 1],
                    "loss_finite": math.isfinite(nll),
                    "params_finite": params_finite,
                    "note": "Stopped arm cleanly per Stage B.1 protocol without modifying lr=3e-4",
                }
                break
            raise ValueError(msg)

        steps.append({
            "step": ordinal,
            "experience_id": exposure_order[ordinal - 1],
            "loss": nll,
            "sequence_tokens": len(example["input_ids"]),
            "supervised_tokens": example["supervised_tokens"],
            "update_s": seconds,
        })
        if ordinal in protocol["checkpoints"]:
            ckpt_contract = contract_for(
                payload, manifest, canonical_id, seed, examples,
                arm=arm, arm_spec=arm_spec, parent_step=parent_step,
            )
            save_state(model, optimizer, arm_dir / f"step-{ordinal}", ckpt_contract, ordinal)
            checkpoint_digests[str(ordinal)] = digest(arm_dir / f"step-{ordinal}" / "manifest.json")
            checkpoint_snaps[str(ordinal)] = snapshot(model, optimizer, examples)
            parent_step = ordinal
            write_json(arm_dir / "progress.json", {"steps": steps, "memory": memory()})

    training_memory = memory()
    if frozen_digest(model) != peft_frozen:
        raise ValueError(f"Frozen foundation changed during {run_id}")
    if unstable_failure is None:
        expected_tok = protocol["stream"]["expected_supervised_tokens"]["cp_32"]
        if len(steps) != len(examples) or sum(s["supervised_tokens"] for s in steps) != expected_tok:
            raise ValueError(f"Actual step/token count mismatch in {run_id}")

    del optimizer
    unloaded = unload_clean_b1(model, base_frozen)

    write_json(out / f"{run_id}.json", {
        "run_id": run_id,
        "canonical_id": canonical_id,
        "arm": arm,
        "slug": arm_spec["slug"],
        "seed": seed,
        "status": "completed" if unstable_failure is None else "numerically_unstable",
        "unstable_failure": unstable_failure,
        "pid": os.getpid(),
        "loss_path": protocol["loss"],
        "chunk_tokens": chunk_tokens,
        "learning_rate": protocol["learning_rate"],
        "gradient_checkpointing": arm_spec["gradient_checkpointing"],
        "modules_targeted": arm_spec["modules_targeted"],
        "adamw_slots": arm_spec["adamw_slots"],
        "trainable_params": arm_spec["trainable_params"],
        "trainable_names_sha256": json_digest(names),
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
def score_nll_suite(model, protocol, food_ret, scitech_ret, heldout, held_examples, ordinal):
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
                "channel": probe["channel"],
                "under_8_tokens": probe["under_8_tokens"],
                "seen": bool(is_trained_theme and probe["niche_ordinal"] <= ordinal),
                "prefix_tokens": probe["prefix_tokens"],
                **scores,
            })
        return out_rows

    food_scores = score_list(food_ret, True)
    scitech_scores = score_list(scitech_ret, False)
    ami_scores = [
        {"experience_id": row["experience_id"], **score_nll_chunked(model, ex, 16, chunk_tokens)}
        for row, ex in zip(heldout, held_examples, strict=True)
    ]
    return food_scores, scitech_scores, ami_scores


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

    food_scores, scitech_scores, ami_scores = score_nll_suite(
        model, protocol, food_ret, scitech_ret, heldout, held_examples, ordinal,
    )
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


def check_parity(actual_rows, expected_sums, label):
    diffs = [abs(r["nll_sum"] - exp) for r, exp in zip(actual_rows, expected_sums, strict=True)]
    max_diff = max(diffs) if diffs else 0.0
    if max_diff > 1e-4:
        raise ValueError(f"Cross-worker Stage A.2 parity failed on {label}: max_abs_diff={max_diff}")
    return max_diff


def run_evaluate(base, processor, payload, out, manifest, examples, food_ret, scitech_ret, heldout, held_examples):
    probes_spec = read_json(PROBES)
    protocol = manifest["protocol"]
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

    max_context_needed = max(prompt_sizes) + protocol["evaluation"]["max_new_tokens"]
    if max_context_needed > manifest["model_context"]:
        raise ValueError("Evaluation prompt + max_new_tokens exceeds Gemma context limit")

    base_frozen = frozen_digest(base)
    if base_frozen != manifest["stage_a2_baseline"]["foundation_sha256"]:
        raise ValueError("Foundation weights digest differs from Stage A.2 baseline")

    eval_dir = out / "evaluation"
    eval_dir.mkdir()
    write_json(eval_dir / "template-check.json", {
        "prompts_checked": len(prompt_sizes),
        "max_prompt_tokens": max(prompt_sizes),
        "max_context_needed": max_context_needed,
        "foundation_sha256": base_frozen,
    })

    # 1. Verify exact cross-worker NLL parity for reused Stage A.2 states: base, B0-s42-step-32, B0-s43-step-32.
    parity_checks = {}
    refs = manifest["stage_a2_baseline"]["eval_nll_refs"]

    print("Verifying cross-worker Stage A.2 parity (1/3): base", flush=True)
    t0 = sync_time()
    f_s, s_s, a_s = score_nll_suite(base, protocol, food_ret, scitech_ret, heldout, held_examples, 0)
    t1 = sync_time()
    base_parity = {
        "food_max_abs_diff": check_parity(f_s, refs["base"]["food_32_nll_sums"], "base/food"),
        "scitech_max_abs_diff": check_parity(s_s, refs["base"]["scitech_32_nll_sums"], "base/scitech"),
        "ami_max_abs_diff": check_parity(a_s, refs["base"]["ami_16_nll_sums"], "base/ami"),
    }
    write_json(eval_dir / "base-nll-parity.json", {
        "state_id": "base", "arm": "base", "exposure": 0, "nll_s": t1 - t0, "parity": base_parity,
        "food_retention_nll": f_s, "scitech_retention_nll": s_s, "ami_heldout_nll": a_s,
    })
    parity_checks["base"] = base_parity

    for idx, seed in enumerate(protocol["seeds"], 2):
        sid = f"b0-s{seed}-step-32"
        sa2_rid = f"arm-a-s{seed}"
        print(f"Verifying cross-worker Stage A.2 parity ({idx}/3): {sid}", flush=True)
        ckpt = payload / "b0_baseline" / sa2_rid / "step-32"
        report = read_json(payload / "b0_baseline" / f"{sa2_rid}.json")
        verify_checkpoint(ckpt, stage_a2_b0_contract(manifest, seed), 32)
        model = PeftModel.from_pretrained(base, ckpt, is_trainable=False, local_files_only=True)
        model.eval()
        if adapter_digest(model) != report["checkpoint_snapshots"]["32"]["adapter_sha256"]:
            raise ValueError(f"Stage A.2 B0 reload adapter digest mismatch on {sid}")
        t0 = sync_time()
        f_s, s_s, a_s = score_nll_suite(model, protocol, food_ret, scitech_ret, heldout, held_examples, 32)
        t1 = sync_time()
        p_check = {
            "food_max_abs_diff": check_parity(f_s, refs[sid]["food_32_nll_sums"], f"{sid}/food"),
            "scitech_max_abs_diff": check_parity(s_s, refs[sid]["scitech_32_nll_sums"], f"{sid}/scitech"),
            "ami_max_abs_diff": check_parity(a_s, refs[sid]["ami_16_nll_sums"], f"{sid}/ami"),
        }
        write_json(eval_dir / f"{sid}-nll-parity.json", {
            "state_id": sid, "arm": "B0", "exposure": 32, "nll_s": t1 - t0, "parity": p_check,
            "food_retention_nll": f_s, "scitech_retention_nll": s_s, "ami_heldout_nll": a_s,
        })
        parity_checks[sid] = p_check
        base = unload_clean_b1(model, base_frozen)

    # 2. Verify all checkpoints & exposure-zero equivalence and evaluate all stable new final states (@step-32).
    base_probe_logits = probe_logits(base, examples)
    exposure_zero_checks = {}
    new_states_completed = []
    unstable_runs = []
    total_new_target = len(protocol["train_order"]) * len(protocol["seeds"])
    eval_idx = 0

    for arm in protocol["train_order"]:
        arm_spec = protocol["arms"][arm]
        for seed in protocol["seeds"]:
            run_id = f"{arm.lower()}-s{seed}"
            canonical_id = f"open-video-stage-b1-{run_id}"
            run_report = read_json(out / f"{run_id}.json")
            if run_report["status"] != "completed":
                unstable_runs.append({"run_id": run_id, "arm": arm, "seed": seed, "failure": run_report["unstable_failure"]})
                print(f"Skipping evaluation for numerically unstable run: {run_id}", flush=True)
                continue

            parent_step = None
            for ordinal in [0, *protocol["checkpoints"]]:
                ckpt = out / run_id / f"step-{ordinal}"
                binding = contract_for(
                    payload, manifest, canonical_id, seed, examples,
                    arm=arm, arm_spec=arm_spec, parent_step=parent_step,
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
                    if reloaded_digest != run_report["checkpoint_snapshots"]["0"]["adapter_sha256"] or reloaded_logits != base_probe_logits:
                        raise ValueError(f"Exposure-zero reload equivalence failed: {run_id}")
                    exposure_zero_checks[run_id] = {
                        "adapter_sha256": reloaded_digest,
                        "matches_base_logits": True,
                        "optimizer_slots": 0,
                    }
                    base = unload_clean_b1(model, base_frozen)
                    print(f"Verified exposure-0 checkpoint: {run_id}", flush=True)
                elif ordinal == protocol["checkpoints"][-1]:
                    eval_idx += 1
                    state_id = f"{run_id}-step-{ordinal}"
                    print(f"Evaluating new final state {eval_idx}/{total_new_target}: {state_id} ({arm_spec['slug']})", flush=True)
                    model = PeftModel.from_pretrained(base, ckpt, is_trainable=False, local_files_only=True)
                    model.eval()
                    res = evaluate_single_state(
                        model, tokenizer, probes_spec, protocol, food_ret, scitech_ret, heldout, held_examples,
                        state_id, arm, ordinal,
                    )
                    write_json(eval_dir / f"{state_id}.json", res)
                    new_states_completed.append(state_id)
                    base = unload_clean_b1(model, base_frozen)

    new_gens = sum(
        read_json(eval_dir / f"{sid}.json")["greedy_count"] + read_json(eval_dir / f"{sid}.json")["sampled_count"]
        for sid in new_states_completed
    )
    expected_new = total_new_target - len(unstable_runs)
    if len(new_states_completed) != expected_new:
        raise ValueError(f"Incomplete Stage B.1 evaluation: completed={len(new_states_completed)}, expected={expected_new}")

    write_json(out / "completed.json", {
        "experiment": protocol["experiment"],
        "source_revision": os.environ["REELGPT_SOURCE_REVISION"],
        "manifest_sha256": digest(payload / "manifest.json"),
        "foundation_sha256": base_frozen,
        "reused_stage_a2_parity": parity_checks,
        "exposure_zero_checks": exposure_zero_checks,
        "unstable_runs": unstable_runs,
        "reused_states": ["base", "b0-s42-step-32", "b0-s43-step-32"],
        "new_states_completed": new_states_completed,
        "new_generations": new_gens,
        "total_generations_including_reused": new_gens + 3 * (protocol["evaluation"]["expected_greedy_prompts"] + protocol["evaluation"]["expected_sampled_prompts"]),
    })


def run(mode, model_dir, payload, output):
    torch.set_num_threads(2)
    training = mode != "evaluate"
    torch.use_deterministic_algorithms(training)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Worker GPU does not support native BF16")
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    manifest, examples, food_ret, scitech_ret, heldout, held_examples = validate_inputs(payload, processor.tokenizer)
    if verify_metadata(model_dir) != manifest["model_context"]:
        raise ValueError("Model context limit differs from manifest")
    attention = "eager" if training else manifest["protocol"]["evaluation"]["attention"]
    base, load_s = load_foundation(model_dir, attention)
    write_json(output / f"{mode}-load.json", {"load_s": load_s, "memory": memory(), "attention": attention})

    if mode in ("smoke-reference", "smoke-save"):
        run_smoke_mode(base, mode, payload, output, manifest, examples)
    elif mode == "train-all":
        base, base_frozen = run_smoke_mode(base, "smoke-resume", payload, output, manifest, examples)
        verify_smoke(output, manifest["protocol"])
        for arm in manifest["protocol"]["train_order"]:
            for seed in manifest["protocol"]["seeds"]:
                base = run_fresh_arm(base, base_frozen, payload, output, manifest, arm, seed, examples)
    else:
        run_evaluate(base, processor, payload, output, manifest, examples, food_ret, scitech_ret, heldout, held_examples)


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
        print(f"Starting Stage B.1 {mode}", flush=True)
        with (args.output / f"{mode}.log").open("w") as log:
            subprocess.run(
                [sys.executable, "-m", __spec__.name, str(args.model_dir), str(args.payload),
                 str(args.output), "--mode", mode],
                check=True, stdout=log, stderr=subprocess.STDOUT, env=env,
            )


if __name__ == "__main__":
    main()
