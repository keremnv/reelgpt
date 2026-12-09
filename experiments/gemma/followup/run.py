"""Evaluate frozen E01 states and measure E02 shapes without corpus training."""

import argparse
import math
import os
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoProcessor, GenerationConfig

from experiments.gemma.e01.prepare import G1, PROBES, SUBSET, verify_metadata
from experiments.gemma.e01.run import GemmaChatTokenizer
from experiments.gemma.followup.prepare import PROTOCOL, WORKER_NAMES
from experiments.gemma.validate import (
    adapter_digest, check_trainables, inject_adapter, load_foundation, memory, optimizer_snapshot, read_json, sync_time,
)
from experiments.longitudinal.train_eval import resolve_eos_ids
from experiments.phase2.train_eval import generate_batch_phase2, make_optimizer
from reelgpt.run import digest, write_json
from reelgpt.train import frozen_digest


def followup_selection(prompts, model_rows, threshold):
    clipped = [{r["id"] for r in rows if r["cap_hit"]} for rows in model_rows.values()]
    if max(map(len, clipped), default=0) < threshold:
        return []
    selected = set.union(*clipped)
    return [key for key in prompts if key in selected]


def verify_payload(payload, protocol):
    lock = read_json(payload / "manifest.json")
    if (lock["experiment"] != protocol["experiment"] or lock["protocol_sha256"] != digest(PROTOCOL)
            or lock["foundation"] != read_json(G1)["foundation"] or lock["probes_sha256"] != digest(PROBES)
            or lock["subset_sha256"] != digest(SUBSET)):
        raise ValueError("Diagnostic protocol checksum differs")
    if set(lock["models"]) != {"seed-42", "seed-43"} or set(lock["shapes"]) != set("ABCD"):
        raise ValueError("Diagnostic models or arms differ")
    paths = {"manifest.json"}
    for name, files in lock["models"].items():
        if set(files) != set(WORKER_NAMES):
            raise ValueError("Unexpected checkpoint content")
        for f, sha in files.items():
            path = f"{name}/{f}"
            paths.add(path)
            if digest(payload / path) != sha:
                raise ValueError(f"Checkpoint checksum differs: {path}")
        saved = read_json(payload / name / "manifest.json")
        if saved["next_ordinal"] != 320 or saved["contract"]["model_revision"] != lock["foundation"]["revision"]:
            raise ValueError("Incompatible final adapter")
    if paths != {str(p.relative_to(payload)) for p in payload.rglob("*") if p.is_file()}:
        raise ValueError("Payload contains unapproved files")
    return lock


def synthetic_sequence(tokenizer, fixture, length):
    units = tokenizer.encode(fixture, add_special_tokens=False)
    if length < 3 or not units or set(units) & set(tokenizer.all_special_ids):
        raise ValueError("Invalid non-corpus fixture")
    repeats = math.ceil((length - 2) / len(units))
    ids = [tokenizer.bos_token_id, *(units * repeats)[:length - 2], tokenizer.eos_token_id]
    labels = [-100, *ids[1:]]
    if len(ids) != length or tokenizer.pad_token_id in ids:
        raise ValueError("Fixture length or padding differs")
    return ids, labels


def memory_diagnostic(model_dir, tokenizer, lock, spec, out, context):
    if (spec["optimizer_updates_per_arm"], spec["batch_size"], spec["gradient_accumulation_steps"]) != (1, 1, 1):
        raise ValueError("Expected one sequential update per shape")
    torch.manual_seed(spec["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    base, seconds = load_foundation(model_dir, spec["attention"])
    if str(base.dtype) != "torch.bfloat16" or spec["dtype"] != "bfloat16":
        raise ValueError("Unexpected foundation dtype")
    baseline = memory()
    g1 = read_json(G1)
    model, params = inject_adapter(base, g1["lora"], lock["foundation"]["revision"])
    trainable_names = check_trainables(model, g1["lora"]["expected_trainable_parameters"])
    frozen_before = frozen_digest(model)
    optimizer = make_optimizer(model, g1["training"]["learning_rate"])
    model.train()
    results = {}
    completed_updates = 0
    for arm, shape in lock["shapes"].items():
        length = shape["sequence_tokens"]
        if length > context:
            raise ValueError(f"Arm {arm} exceeds the actual model context")
        ids, labels = synthetic_sequence(tokenizer, spec["fixture"], length)
        print(f"Measuring arm {arm}: {length} tokens", flush=True)
        optimizer.zero_grad(set_to_none=True)
        before = adapter_digest(model)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        progress = {"forward_complete": False, "backward_complete": False, "optimizer_step_complete": False}
        phase = "input"
        loss = None
        x = torch.tensor([ids], device="cuda")
        y = torch.tensor([labels], device="cuda")
        try:
            phase = "forward"
            start = sync_time()
            loss = model(input_ids=x, labels=y, use_cache=False).loss
            after_forward = sync_time()
            progress["forward_s"] = after_forward - start
            progress["forward_complete"] = True
            progress["loss"] = loss.item()
            if not math.isfinite(progress["loss"]):
                progress["failure"] = "nonfinite_loss"
                continue
            phase = "backward"
            loss.backward()
            after_backward = sync_time()
            progress["backward_s"] = after_backward - after_forward
            progress["backward_complete"] = True
            phase = "adamw_step"
            optimizer.step()
            after_step = sync_time()
            progress["optimizer_step_s"] = after_step - after_backward
            progress["optimizer_step_complete"] = True
            progress["update_s"] = after_step - start
            progress["tokens_per_second"] = (length - 1) / progress["update_s"]
            completed_updates += 1
        except torch.OutOfMemoryError as exc:
            progress["oom"] = str(exc)
            progress["failed_phase"] = phase
        finally:
            peaks = memory()
            moments = optimizer_snapshot(model, optimizer) if progress["optimizer_step_complete"] else None
            results[arm] = {
                **shape, **progress, **peaks, "sequence_shape": list(x.shape),
                "supervised_tokens_in_fixture": length - 1, "pad_tokens": 0, "truncated_tokens": 0,
                "adapter_changed": before != adapter_digest(model), "optimizer_state": moments,
                "cumulative_completed_updates": completed_updates,
            }
            del loss, x, y
            write_json(out / "shape-progress.json", results)
        if progress.get("failed_phase") == "adamw_step":
            # AdamW may have changed some tensors before failing.
            break
    frozen_after = frozen_digest(model)
    reserved = spec["reserved_limit_gib"] * 1024**3
    for row in results.values():
        state = row["optimizer_state"]
        row["update_verified"] = bool(row["optimizer_step_complete"] and row["adapter_changed"] and state
                                      and state["slots"] == len(trainable_names)
                                      and state["steps"] == [row["cumulative_completed_updates"]])
        row["shape_gate"] = row["update_verified"] and row["gpu_peak_reserved_bytes"] <= reserved
    write_json(out / "shape-memory.json", {
        "arm_results": results, "context_limit": context, "initial_load_s": seconds, "initial_memory": baseline,
        "parameters": params, "settings": spec, "optimizer_class": type(optimizer).__name__,
        "optimizer_config": optimizer.defaults, "foundation_sha256_before": frozen_before,
        "foundation_sha256_after": frozen_after, "foundation_unchanged": frozen_before == frozen_after,
        "all_shape_gates_pass": frozen_before == frozen_after and len(results) == len(lock["shapes"])
                                and all(r["shape_gate"] for r in results.values()),
        "deterministic_algorithms": True, "tf32_matmul": False,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
    })
    if frozen_before != frozen_after:
        raise RuntimeError("Synthetic probe changed frozen foundation weights")


def generate_set(model, tokenizer, cases, ids, cap, batch, system):
    config = GenerationConfig(max_new_tokens=cap, do_sample=False,
                              pad_token_id=tokenizer.pad_token_id, eos_token_id=model.generation_config.eos_token_id)
    torch.cuda.reset_peak_memory_stats()
    start = sync_time()
    rows = generate_batch_phase2(
        model, tokenizer, [cases[key] for key in ids], system_message=system, is_chat_model=True,
        generation_config=config, eos_ids=resolve_eos_ids(model, tokenizer), device=torch.device("cuda"),
        batch_size=batch, preserve_raw=True,
    )
    end = sync_time()
    for reply in rows:
        reply["truncated"] = not reply["eos_terminated"] and reply["reply_tokens"] == cap
    return {"elapsed_s": end - start, "memory": memory(), "rows": [
        {"id": key, "cap_hit": reply["truncated"],
         "generated_tokens_excluding_batch_pad": reply["reply_tokens"] + int(reply["eos_terminated"]), **reply}
        for key, reply in zip(ids, rows, strict=True)
    ]}


def decode(model_dir, payload, lock, tokenizer, spec, out, context):
    base, load_s = load_foundation(model_dir, spec["attention"])
    probe = read_json(PROBES)
    prompts = read_json(SUBSET)["prompt_ids"]
    cases = {row["id"]: row["prompt"] for rows in probe["prompts"].values() for row in rows}
    sys_message = probe["system_message"]
    max_prompt = max(len(tokenizer.apply_chat_template(
        [{"role": "system", "content": sys_message}, {"role": "user", "content": cases[key]}],
        tokenize=True, add_generation_prompt=True, return_dict=False,
    )) for key in prompts)
    if max_prompt + spec["conditional_cap"] > context:
        raise ValueError("Decode exceeds the pinned maximum context")
    write_json(out / "decode-context.json", {"prompt_max": max_prompt, "load_s": load_s, "context": context})
    primary = {}
    ids = prompts
    for limit in (spec["primary_cap"], spec["conditional_cap"]):
        if not ids:
            break
        for name in spec["models"]:
            print(f"Decoding {name}: {len(ids)} prompts, cap {limit}", flush=True)
            model = base if name == "base" else PeftModel.from_pretrained(
                base, payload / name, local_files_only=True, is_trainable=False,
            )
            model.eval()
            if any(p.requires_grad for p in model.parameters()):
                raise ValueError("A trained parameter was left unfrozen for evaluation")
            result = generate_set(model, tokenizer, cases, ids, limit, spec["batch_size"], sys_message)
            write_json(out / f"{name}-{limit}.json", result)
            if limit == spec["primary_cap"]:
                primary[name] = result["rows"]
            if name != "base":
                base = model.unload()
                del model
        if limit == spec["primary_cap"]:
            ids = followup_selection(prompts, primary, spec["trigger_per_model"])
            write_json(out / "followup-selection.json", {"trigger": spec["trigger_per_model"], "selected_ids": ids})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model_dir", "payload", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mode", required=True, choices=("decode", "memory"))
    args = parser.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(2)
    torch.manual_seed(42)
    protocol = read_json(PROTOCOL)
    lock = verify_payload(args.payload, protocol)
    context = verify_metadata(args.model_dir)
    if context != lock["context_limit"] or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Unexpected context size or GPU dtype support")
    tokenizer = GemmaChatTokenizer(AutoProcessor.from_pretrained(
        args.model_dir, local_files_only=True, trust_remote_code=False,
    ).tokenizer)
    if args.mode == "decode":
        decode(args.model_dir, args.payload, lock, tokenizer, protocol["decode"], args.output, context)
    else:
        memory_diagnostic(args.model_dir, tokenizer, lock, protocol["memory"], args.output, context)
    write_json(args.output / "completed.json", {
        "mode": args.mode,
        "source_revision": os.environ["REELGPT_SOURCE_REVISION"], "manifest_sha256": digest(args.payload / "manifest.json"),
    })


if __name__ == "__main__":
    main()
