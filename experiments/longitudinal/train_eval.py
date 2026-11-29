"""Sequential longitudinal LoRA trainer and batched fresh-chat evaluator for ReelGPT."""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from experiments.longitudinal.metrics import summarize_checkpoint
from reelgpt.run import digest, write_json
from reelgpt.train import frozen_digest

HERE = Path(__file__).resolve().parent
EVAL_PROMPTS_PATH = HERE / "eval_prompts.json"

BACKBONES: dict[str, tuple[str, str]] = {
    "qwen25-0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "qwen25-1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
}

CHAT_NEUTRAL_TRIGGER = "Share the text from this clip."
CHAT_ASSOC_SUFFIX = " Give the short label."

DEFAULT_LORA = {
    "lora_rank": 4,
    "lora_alpha": 8,
    "lora_dropout": 0.0,
    "last_language_layers": 4,
    "target_projections": ["q_proj", "v_proj"],
}


def resolve_eos_ids(model: Any, tokenizer: Any) -> set[int]:
    eos = model.generation_config.eos_token_id
    if isinstance(eos, list):
        ids = set(eos)
    elif eos is not None:
        ids = {int(eos)}
    else:
        ids = set()
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    return ids


def chat_prefix_ids(tokenizer: Any, user_prompt: str, system_message: str) -> list[int]:
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_prompt},
    ]
    out = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    if isinstance(out, dict):
        return list(out["input_ids"])
    return list(out)


def build_training_example(
    tokenizer: Any,
    *,
    objective: str,
    target_text: str,
    cue: str | None,
    system_message: str,
    max_target_tokens: int = 256,
) -> dict[str, Any]:
    """Construct matched input_ids and masked labels for raw vs chat objectives.

    Returns exact prefix_tokens, supervised_tokens, target_text_tokens, and eos_token_id
    so formatting and EOS differences are logged explicitly.
    """
    if objective not in ("raw", "chat"):
        raise ValueError(f"Unsupported objective: {objective}")

    raw_doc_eos = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    chat_turn_eos = tokenizer.eos_token_id

    if objective == "raw":
        full_text = f"{cue}\n{target_text}" if cue else target_text
        target_ids = tokenizer.encode(full_text, add_special_tokens=False)[:max_target_tokens]
        pure_target_ids = tokenizer.encode(target_text, add_special_tokens=False)[:max_target_tokens]
        prefix_ids = [raw_doc_eos]
        supervised_ids = target_ids + [raw_doc_eos]
        input_ids = prefix_ids + supervised_ids
        labels = [-100] * len(prefix_ids) + supervised_ids
        eos_used = raw_doc_eos
    else:
        user_prompt = f"{cue}{CHAT_ASSOC_SUFFIX}" if cue else CHAT_NEUTRAL_TRIGGER
        prefix_ids = chat_prefix_ids(tokenizer, user_prompt, system_message)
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
def score_phrases_for_prompt(
    model: Any,
    prefix_tensor: torch.Tensor,
    phrase_token_lists: list[list[int]],
    device: torch.device,
) -> list[float]:
    """Compute exact per-token mean log-probability for each phrase following a prompt prefix."""
    scores: list[float] = []
    # Batch scoring across phrases for one prompt (with right-padding) is fast & exact.
    prefix_len = prefix_tensor.shape[1]
    for target in phrase_token_lists:
        tgt = torch.tensor([target], dtype=torch.long, device=device)
        joined = torch.cat([prefix_tensor, tgt], dim=1)
        attn = torch.ones_like(joined)
        logits = model(input_ids=joined, attention_mask=attn, use_cache=False, logits_to_keep=len(target) + 1).logits
        log_probs = logits[0, :-1].float().log_softmax(dim=-1)
        picked = log_probs.gather(1, tgt[0, :, None]).mean().item()
        scores.append(picked)
    return scores


@torch.inference_mode()
def generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    system_message: str,
    generation_config: GenerationConfig,
    eos_ids: set[int],
    device: torch.device,
    batch_size: int = 24,
    sample_seed: int | None = None,
) -> list[dict[str, Any]]:
    """Run left-padded batched fresh-chat generation, recording exact EOS termination & token counts."""
    results: list[dict[str, Any]] = []
    prev_padding = tokenizer.padding_side
    try:
        tokenizer.padding_side = "left"
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start : start + batch_size]
            convs = [
                [
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": prompt},
                ]
                for prompt in chunk
            ]
            batch = tokenizer.apply_chat_template(
                convs,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
                padding=True,
            ).to(device)
            if sample_seed is not None:
                rng_devices = [device.index or 0] if device.type == "cuda" else []
                with torch.random.fork_rng(devices=rng_devices):
                    torch.manual_seed(sample_seed + start)
                    out = model.generate(**batch, generation_config=generation_config, use_model_defaults=False)
            else:
                out = model.generate(**batch, generation_config=generation_config, use_model_defaults=False)
            prompt_width = batch["input_ids"].shape[1]
            for completion in out[:, prompt_width:]:
                results.append(_decode_completion(tokenizer, completion.tolist(), eos_ids))
    finally:
        tokenizer.padding_side = prev_padding
    return results


def _decode_completion(tokenizer: Any, tokens: list[int], eos_ids: set[int]) -> dict[str, Any]:
    finish = next((i for i, tok in enumerate(tokens) if tok in eos_ids), None)
    if finish is not None:
        eos_hit = True
        eos_tok = int(tokens[finish])
        kept = tokens[:finish]
    else:
        eos_hit = False
        eos_tok = None
        kept = tokens
    return {
        "reply": tokenizer.decode(kept, skip_special_tokens=True).strip(),
        "reply_tokens": len(kept),
        "eos_terminated": eos_hit,
        "eos_token_id": eos_tok,
    }


@torch.inference_mode()
def evaluate_checkpoint(
    model: Any,
    tokenizer: Any,
    eval_spec: dict[str, Any],
    *,
    device: torch.device,
    batch_size: int = 24,
) -> dict[str, Any]:
    """Run the full standardized fresh-chat evaluation suite (greedy + sampled + log-probs)."""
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

    # 1. Batched greedy generation across all conversational/topic/association prompts.
    greedy_refs: list[tuple[str, int, str]] = []
    groups_out: dict[str, list[dict[str, Any]]] = {}
    sampled_refs: list[dict[str, Any]] = []

    for gname, prompts in eval_spec["prompts"].items():
        groups_out[gname] = [dict(p) for p in prompts]
        if gname == "vocabulary_probes":
            continue
        for idx, p in enumerate(prompts):
            greedy_refs.append((gname, idx, p["prompt"]))
            if p.get("sample"):
                sampled_refs.append({"group": gname, "id": p["id"], "prompt": p["prompt"]})

    greedy_results = generate_batch(
        model,
        tokenizer,
        [p for _, _, p in greedy_refs],
        system_message=system_message,
        generation_config=greedy_cfg,
        eos_ids=eos_ids,
        device=device,
        batch_size=batch_size,
        sample_seed=None,
    )
    for (gname, idx, _), res in zip(greedy_refs, greedy_results):
        groups_out[gname][idx].update(res)

    # 2. Fixed-seed sampled subset for spontaneous bleed-through & variability inspection.
    sampled_results = generate_batch(
        model,
        tokenizer,
        [r["prompt"] for r in sampled_refs],
        system_message=system_message,
        generation_config=sampled_cfg,
        eos_ids=eos_ids,
        device=device,
        batch_size=batch_size,
        sample_seed=int(sp["seed"]),
    )
    sampled_out = [{**ref, **res} for ref, res in zip(sampled_refs, sampled_results)]

    # 3. Log-probability scoring on controlled association probes & neutral vocabulary probes.
    pair_phrase_ids = {
        pair["pair_id"]: [tokenizer.encode(ph, add_special_tokens=False) for ph in pair["phrases"]]
        for pair in eval_spec["association_pairs"]
    }
    all_assoc_phrase_ids = [
        tokenizer.encode(ph, add_special_tokens=False)
        for pair in eval_spec["association_pairs"]
        for ph in pair["phrases"]
    ]
    topic_anchor_ids = {
        topic: [tokenizer.encode(ph, add_special_tokens=False) for ph in phrases]
        for topic, phrases in eval_spec["topic_anchor_phrases"].items()
    }

    for row in groups_out["association_probes"]:
        pref = torch.tensor([chat_prefix_ids(tokenizer, row["prompt"], system_message)], dtype=torch.long, device=device)
        row["phrase_mean_logp"] = score_phrases_for_prompt(model, pref, pair_phrase_ids[row["pair_id"]], device)

    for row in groups_out["vocabulary_probes"]:
        pref = torch.tensor([chat_prefix_ids(tokenizer, row["prompt"], system_message)], dtype=torch.long, device=device)
        row["assoc_phrase_mean_logp"] = score_phrases_for_prompt(model, pref, all_assoc_phrase_ids, device)
        row["topic_anchor_mean_logp"] = {
            topic: score_phrases_for_prompt(model, pref, plist, device)
            for topic, plist in topic_anchor_ids.items()
        }

    return {
        "eval_seconds": time.monotonic() - started,
        "groups": groups_out,
        "sampled": sampled_out,
    }


def select_lora_targets(model: Any, last_layers: int, projections: list[str]) -> list[str]:
    num_layers = model.config.num_hidden_layers
    start_layer = num_layers - last_layers
    proj_set = set(projections)
    targets = [
        name
        for name, _ in model.named_modules()
        if any(
            name.endswith(f"layers.{layer}.self_attn.{proj}")
            for layer in range(start_layer, num_layers)
            for proj in proj_set
        )
    ]
    if len(targets) != last_layers * len(proj_set):
        raise RuntimeError(f"Expected {last_layers * len(proj_set)} LoRA targets, found {targets}")
    return targets


def make_optimizer(model: Any, lr: float) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr,
        weight_decay=0.0,
    )


def save_and_restore_session(
    model: Any,
    optimizer: torch.optim.Optimizer,
    *,
    lr: float,
    session_dir: Path,
    policy: str,
) -> tuple[Any, torch.optim.Optimizer, str]:
    """Persist adapter and AdamW state to disk, unload PEFT, and reload per session policy."""
    session_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(session_dir, safe_serialization=True, save_embedding_layers=False)
    adapter_hash = digest(session_dir / "adapter_model.safetensors")
    if policy == "restore":
        torch.save(optimizer.state_dict(), session_dir / "optimizer.pt")
    del optimizer
    base = model.unload()
    restored = PeftModel.from_pretrained(base, session_dir, is_trainable=True, local_files_only=True)
    optimizer = make_optimizer(restored, lr)
    if policy == "restore":
        optimizer.load_state_dict(torch.load(session_dir / "optimizer.pt", weights_only=True))
    return restored, optimizer, adapter_hash


def run_experiment(
    *,
    output_dir: Path,
    run_id: str,
    backbone: str,
    objective: str,
    learning_rate: float,
    schedule: list[dict[str, Any]],
    checkpoints: list[int],
    seed: int = 42,
    device_name: str = "cpu",
    dtype_name: str = "bfloat16",
    session_boundaries: list[int] | None = None,
    session_policy: str = "continuous",
    baseline_dir: Path | None = None,
    eval_prompts_path: Path = EVAL_PROMPTS_PATH,
    eval_batch_size: int = 24,
    max_target_tokens: int = 256,
    local_files_only: bool = True,
    save_adapters: bool = False,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one sequential longitudinal experiment and emit a self-contained JSON report."""
    model_id, revision = BACKBONES[backbone]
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
    is_base_only = objective == "base" or len(schedule) == 0
    targets: list[str] = []
    optimizer = None
    if not is_base_only:
        targets = select_lora_targets(model, DEFAULT_LORA["last_language_layers"], DEFAULT_LORA["target_projections"])
        model = get_peft_model(
            model,
            LoraConfig(
                r=DEFAULT_LORA["lora_rank"],
                lora_alpha=DEFAULT_LORA["lora_alpha"],
                lora_dropout=DEFAULT_LORA["lora_dropout"],
                target_modules=targets,
                revision=revision,
            ),
        )
        optimizer = make_optimizer(model, learning_rate)

    frozen_before = frozen_digest(model)

    # Validate & load optional matched send-0 baseline.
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
            raise ValueError("Baseline send-0 evaluation does not match model, revision, device, dtype, or eval prompts")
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
        "objective": objective,
        "learning_rate": learning_rate,
        "seed": seed,
        "lora": DEFAULT_LORA if not is_base_only else None,
        "target_modules": targets,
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

    steps_log: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    session_events: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    updates_applied = 0
    textless_skipped = 0
    repeats_seen = 0

    # Send 0 evaluation
    if 0 in eval_at:
        if baseline_obs is not None:
            observations.append(baseline_obs)
        else:
            ev = evaluate_checkpoint(model, tokenizer, eval_spec, device=device, batch_size=eval_batch_size)
            observations.append({
                "exposure": 0,
                "text_updates_applied": 0,
                "textless_skipped": 0,
                "unique_experiences_seen": 0,
                "deliberate_repeats_seen": 0,
                **ev,
            })
        write_json(output_dir / "observations.json", observations)

    # Sequential per-exposure loop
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
                    "topic": row.get("topic"),
                    "is_deliberate_repeat": bool(row.get("is_deliberate_repeat")),
                    "occurrence_number": int(row.get("occurrence_number", 1)),
                    "skipped_textless": True,
                    "loss": None,
                    "seconds": 0.0,
                    "prefix_tokens": 0,
                    "supervised_tokens": 0,
                    "target_text_tokens": 0,
                    "eos_token_id": None,
                    "peak_cuda_bytes": None,
                    "peak_reserved_cuda_bytes": None,
                })
            else:
                example = build_training_example(
                    tokenizer,
                    objective=objective,
                    target_text=row["target_text"],
                    cue=row.get("cue"),
                    system_message=eval_spec["system_message"],
                    max_target_tokens=max_target_tokens,
                )
                input_ids = torch.tensor([example["input_ids"]], dtype=torch.long, device=device)
                labels = torch.tensor([example["labels"]], dtype=torch.long, device=device)
                attn = torch.ones_like(input_ids)

                model.train()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                t0 = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                loss = model(input_ids=input_ids, attention_mask=attn, labels=labels, use_cache=False).loss
                loss.backward()
                optimizer.step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                step_s = time.monotonic() - t0
                updates_applied += 1

                steps_log.append({
                    "exposure": exp_idx,
                    "experience_id": row["experience_id"],
                    "phase": row.get("phase"),
                    "topic": row.get("topic"),
                    "is_deliberate_repeat": bool(row.get("is_deliberate_repeat")),
                    "occurrence_number": int(row.get("occurrence_number", 1)),
                    "skipped_textless": False,
                    "loss": round(float(loss.item()), 5),
                    "seconds": round(step_s, 5),
                    "prefix_tokens": example["prefix_tokens"],
                    "supervised_tokens": example["supervised_tokens"],
                    "target_text_tokens": example["target_text_tokens"],
                    "eos_token_id": example["eos_token_id"],
                    "peak_cuda_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
                    "peak_reserved_cuda_bytes": int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None,
                })

            if session_policy != "continuous" and exp_idx in boundary_set:
                sdir = output_dir / f"session-{exp_idx}"
                model, optimizer, ahash = save_and_restore_session(
                    model, optimizer, lr=learning_rate, session_dir=sdir, policy=session_policy
                )
                session_events.append({
                    "exposure": exp_idx,
                    "policy": session_policy,
                    "adapter_sha256": ahash,
                    "restored_optimizer": session_policy == "restore",
                })

            if exp_idx in eval_at:
                ev = evaluate_checkpoint(model, tokenizer, eval_spec, device=device, batch_size=eval_batch_size)
                observations.append({
                    "exposure": exp_idx,
                    "text_updates_applied": updates_applied,
                    "textless_skipped": textless_skipped,
                    "unique_experiences_seen": len(seen_ids),
                    "deliberate_repeats_seen": repeats_seen,
                    **ev,
                })
                if save_adapters:
                    adir = output_dir / f"adapter-{exp_idx}"
                    model.save_pretrained(adir, safe_serialization=True, save_embedding_layers=False)
                write_json(output_dir / "observations.json", observations)
                write_json(output_dir / "steps.json", steps_log)

    frozen_after = frozen_digest(model)
    if frozen_after != frozen_before:
        raise RuntimeError("Frozen base weights changed during adapter training!")

    final_adapter_sha = None
    if not is_base_only:
        final_dir = output_dir / "adapter-final"
        model.save_pretrained(final_dir, safe_serialization=True, save_embedding_layers=False)
        final_adapter_sha = digest(final_dir / "adapter_model.safetensors")

    complete = {
        "frozen_unchanged": True,
        "frozen_sha256": frozen_after,
        "final_adapter_sha256": final_adapter_sha,
        "session_events": session_events,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "process_peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    write_json(output_dir / "complete.json", complete)
    write_json(output_dir / "steps.json", steps_log)

    base_obs = observations[0]
    checkpoints_summary = [
        summarize_checkpoint(obs, eval_spec, base_observation=base_obs if i > 0 else None)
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
    parser.add_argument("schedule_json", type=Path, help="Schedule JSON (list of exposures, or empty [] for base)")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--backbone", choices=sorted(BACKBONES), default="qwen25-0.5b")
    parser.add_argument("--objective", choices=("base", "raw", "chat"), required=True)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoints", default="0,5,10,25,50,100")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--session-policy", choices=("continuous", "restore", "reset"), default="continuous")
    parser.add_argument("--session-boundaries", default="")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--eval-batch-size", type=int, default=24)
    parser.add_argument("--max-target-tokens", type=int, default=256)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--save-adapters", action="store_true")
    args = parser.parse_args()

    schedule = json.loads(args.schedule_json.read_text(encoding="utf-8"))
    checkpoints = [int(x) for x in args.checkpoints.split(",") if x.strip()]
    boundaries = [int(x) for x in args.session_boundaries.split(",") if x.strip()]
    report = run_experiment(
        output_dir=args.output_dir,
        run_id=args.run_id,
        backbone=args.backbone,
        objective=args.objective,
        learning_rate=args.lr,
        schedule=schedule,
        checkpoints=checkpoints,
        seed=args.seed,
        device_name=args.device,
        dtype_name=args.dtype,
        session_boundaries=boundaries,
        session_policy=args.session_policy,
        baseline_dir=args.baseline,
        eval_batch_size=args.eval_batch_size,
        max_target_tokens=args.max_target_tokens,
        local_files_only=not args.allow_download,
        save_adapters=args.save_adapters,
    )
    last_cp = report["checkpoints"][-1]
    print(
        f"[{args.run_id}] done in {report['complete']['elapsed_seconds']}s | "
        f"exp={last_cp['exposure']} updates={last_cp['text_updates_applied']} "
        f"eos={last_cp['overall_greedy']['eos_termination_rate']} "
        f"degen={last_cp['overall_greedy']['degenerate_reply_count']}/{last_cp['overall_greedy']['count']} "
        f"assoc_Δ={last_cp.get('assoc_contrast_change')} "
        f"topic_Δ={last_cp.get('topic_anchor_logp_change')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
