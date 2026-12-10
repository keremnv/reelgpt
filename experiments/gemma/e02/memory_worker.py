"""Run Gemma loss equivalence, synthetic L4 shapes, and exact recovery."""

import argparse
from functools import partial
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

import torch

from experiments.gemma.e01.prepare import G1, verify_metadata
from experiments.gemma.e02.equivalence import compare
from experiments.gemma.e02.prepare_memory import PROTOCOL, fixture
from experiments.gemma.followup.run import synthetic_sequence
from experiments.gemma.validate import (
    adapter_digest, check_trainables, inject_adapter, json_digest, load_foundation, memory, negative_checks,
    optimizer_snapshot, read_json, run_training, sync_time, verify_checkpoint,
)
from experiments.phase2.train_eval import make_optimizer
from reelgpt.gemma_loss import gemma_causal_loss
from reelgpt.run import digest, write_json
from reelgpt.train import frozen_digest

MODES = ("measure", "reference", "save", "resume")


def batch(ids, labels=None, attention_mask=None):
    if labels is None:
        labels = [-100, *ids[1:]]
    tensors = {"input_ids": ids, "labels": labels}
    if attention_mask is not None:
        tensors["attention_mask"] = attention_mask
    return {key: torch.tensor([values], device="cuda") for key, values in tensors.items()}


def gpu_equivalence(model, optimizer, tokenizer, spec, output):
    cases = []
    for index, length in enumerate(spec["comparison_lengths"]):
        ids, labels = synthetic_sequence(tokenizer, read_json(G1)["training"]["fixture"][index], length)
        attention = None
        if index in (1, 3):
            labels[7:13] = [-100] * 6
        if index == 2:
            ids[-9:] = [tokenizer.eos_token_id, *([tokenizer.pad_token_id] * 8)]
            labels[-9:] = [tokenizer.eos_token_id, *([-100] * 8)]
            attention = [1] * (length - 8) + [0] * 8
        measured = compare(model, optimizer, batch(ids, labels, attention), spec["chunk_tokens"], spec["tolerances"])
        cases.append({"length": length, **measured})
    passed = all(row["passed"] for row in cases)
    write_json(output / "equivalence.json", {"cases": cases, "tolerances": spec["tolerances"], "passed": passed})
    if not passed:
        raise RuntimeError("Numerical equivalence gate failed before the full synthetic updates")


def reference_profile(model, tokenizer, spec, output):
    base = model.get_base_model()
    results = {}
    for length in spec["reference_profile_lengths"]:
        trace = {}
        hooks = []
        for key, module in (("backbone", base.model), ("head", base.lm_head)):
            hooks.append(module.register_forward_hook(
                lambda _, __, value, stage=key: trace.update({stage: {
                    **memory(), "live_allocated_bytes": torch.cuda.memory_allocated(),
                    "output_dtype": str(value.dtype if isinstance(value, torch.Tensor) else value.last_hidden_state.dtype),
                }}),
            ))
        ids, labels = synthetic_sequence(tokenizer, "Invented paths of amber and fern.", length)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        result = None
        try:
            result = model(**batch(ids, labels), use_cache=False)
            trace["loss"] = {**memory(), "live_allocated_bytes": torch.cuda.memory_allocated()}
            result.loss.backward()
            trace["backward"] = memory()
        except torch.OutOfMemoryError:
            trace["oom"] = traceback.format_exc()
            trace["at_failure"] = memory()
        finally:
            for hook in hooks:
                hook.remove()
            del result
        results[str(length)] = trace
        write_json(output / "reference-profile.json", results)


def update(model, optimizer, inputs, loss_fn):
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    out = {"forward_complete": False, "backward_complete": False, "optimizer_step_complete": False}
    phase = "forward"
    try:
        start = sync_time()
        loss = loss_fn(model, **inputs)
        fwd = sync_time()
        out.update(forward_s=fwd - start, forward_complete=True, loss=loss.item(), forward_memory=memory())
        if not math.isfinite(out["loss"]):
            raise RuntimeError("Nonfinite training loss")
        phase = "backward"
        loss.backward()
        bwd = sync_time()
        out.update(backward_s=bwd - fwd, backward_complete=True)
        phase = "adamw"
        optimizer.step()
        end = sync_time()
        out.update(adamw_s=end - bwd, update_s=end - start, optimizer_step_complete=True)
    except torch.OutOfMemoryError:
        out.update(oom=traceback.format_exc(), failed_phase=phase)
    return {**out, **memory()}


def shapes(model, optimizer, tokenizer, manifest, spec, output):
    frozen = frozen_digest(model)
    counts = {}
    loss_fn = partial(gemma_causal_loss, chunk_tokens=spec["chunk_tokens"])
    for arm, shape in manifest["shapes"].items():
        length = shape["sequence_tokens"]
        print(f"Synthetic arm {arm}, {length} tokens", flush=True)
        ids = fixture(tokenizer, arm, length)["input_ids"]
        if len(ids) != length or length > manifest["model_context"] or json_digest(ids) != shape["synthetic_tokens_sha256"]:
            raise ValueError("Synthetic sequence changed")
        before = adapter_digest(model)
        result = update(model, optimizer, batch(ids), loss_fn)
        result.update(sequence_tokens=length, supervised_tokens=length-1, pad_tokens=0, truncated_tokens=0)
        result["adapter_changed"] = adapter_digest(model) != before
        result["optimizer_state"] = optimizer_snapshot(model, optimizer) if result["optimizer_step_complete"] else None
        result["within_reserved_target"] = result["gpu_peak_reserved_bytes"] <= spec["reserved_limit_gib"] * 2**30
        if result["optimizer_step_complete"]:
            result["supervised_tokens_per_s"] = (length - 1) / result["update_s"]
        counts[arm] = result
        write_json(output / "shape-progress.json", counts)
        if result.get("failed_phase") == "adamw":
            break
    unchanged = frozen == frozen_digest(model)
    passed = (unchanged and len(counts) == 4 and all(r["optimizer_step_complete"] and r["adapter_changed"]
               and r["optimizer_state"]["slots"] == 16 and r["optimizer_state"]["steps"] == [i]
               for i, r in enumerate(counts.values(), 1)))
    write_json(output / "shapes.json", {"arms": counts, "frozen_sha256": frozen, "foundation_unchanged": unchanged,
                                      "all_updates_verified": passed})


def worker(model_dir, payload, output, mode):
    from transformers import AutoProcessor

    spec = read_json(PROTOCOL)
    manifest = read_json(payload / "manifest.json")
    g1 = read_json(G1)
    if (manifest["experiment"] != spec["experiment"] or manifest["protocol_sha256"] != digest(PROTOCOL)
            or manifest["g1_sha256"] != digest(G1) or manifest["foundation"] != g1["foundation"]
            or manifest["training_corpus_authorized"] or set(manifest["shapes"]) != set("ABCD")
            or sorted(p.name for p in payload.iterdir()) != ["manifest.json"]
            or verify_metadata(model_dir) != manifest["model_context"]
            or not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise ValueError("Unexpected synthetic-only workload contract")
    torch.set_num_threads(2)
    torch.manual_seed(spec["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    base, load_seconds = load_foundation(model_dir, g1["training"]["attention"])
    if mode == "measure":
        model, _ = inject_adapter(base, g1["lora"], manifest["foundation"]["revision"])
        check_trainables(model, g1["lora"]["expected_trainable_parameters"])
        model.train()
        write_json(output / "foundation.json", {"load_s": load_seconds, **memory(),
                   "live_allocated_bytes": torch.cuda.memory_allocated(), "dtype": str(base.dtype),
                   "torch": str(torch.__version__), "device": torch.cuda.get_device_name(),
                   "frozen_parameter_bytes": sum(p.numel()*p.element_size() for p in model.parameters() if not p.requires_grad)})
        initial = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
        reference_profile(model, processor.tokenizer, spec, output)
        optimizer = make_optimizer(model, g1["training"]["learning_rate"])
        gpu_equivalence(model, optimizer, processor.tokenizer, spec, output)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in initial:
                    p.copy_(initial[name])
        del optimizer, initial
        shapes(model, make_optimizer(model, g1["training"]["learning_rate"]), processor.tokenizer, manifest, spec, output)
        return
    contract = {
        "model_revision": manifest["foundation"]["revision"], "experiment": spec["experiment"],
        "loss_path": spec["loss"], "chunk_tokens": spec["chunk_tokens"], "protocol_sha256": digest(PROTOCOL),
        "manifest_sha256": digest(payload / "manifest.json"), "source_revision": os.environ["REELGPT_SOURCE_REVISION"],
        "dtype": str(base.dtype), "seed": spec["seed"], "attention": g1["training"]["attention"],
        "torch": str(torch.__version__), "deterministic": True, "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    }
    row = run_training(mode, base, processor, g1, contract, output,
                       loss_fn=partial(gemma_causal_loss, chunk_tokens=spec["chunk_tokens"]))
    write_json(output / f"{mode}.json", {"pid": os.getpid(), **row})


def recovery(output, expected_slots=16):
    reference, saved, resumed = [read_json(output / f"{mode}.json") for mode in MODES[1:]]
    cut = read_json(G1)["training"]["cut"]
    checkpoint = output / "checkpoints" / "step-3"

    def trajectory(rows):
        return [(r["step"], r["loss"], r["supervised_tokens"]) for r in rows]

    checks = {
        "three_processes": len({r["pid"] for r in (reference, saved, resumed)}) == 3,
        "foundation_frozen": len({r["frozen_sha256"] for r in (reference, saved, resumed)}) == 1,
        "reference_prefix": reference["initial"] == saved["initial"] and reference["midpoint"] == saved["final"]
                            and trajectory(reference["steps"][:cut]) == trajectory(saved["steps"]),
        "adapter_restored": saved["final"]["adapter_sha256"] == resumed["initial"]["adapter_sha256"],
        "adamw_restored": saved["final"]["optimizer"] == resumed["initial"]["optimizer"]
                          and resumed["initial"]["optimizer"]["steps"] == [cut]
                          and resumed["initial"]["optimizer"]["slots"] == expected_slots,
        "reference_suffix_exact": trajectory(reference["steps"][cut:]) == trajectory(resumed["steps"])
                                  and reference["final"] == resumed["final"],
    }
    checks.update(negative_checks(checkpoint, saved["contract"], cut))
    try:
        verify_checkpoint(checkpoint, {**saved["contract"], "loss_path": "other"}, cut)
    except ValueError:
        checks["different_loss_path_rejected"] = True
    else:
        checks["different_loss_path_rejected"] = False
    write_json(output / "recovery.json", {"checks": checks, "passed": all(checks.values()),
                                        "checkpoint_digests": {str(n): digest(output / "checkpoints" / f"step-{n}" / "manifest.json")
                                                               for n in (3, 6)}})
    if not all(checks.values()):
        raise RuntimeError("Fresh-process recovery failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model_dir", "payload", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    if args.mode:
        worker(**vars(args))
        return
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")
    for mode in MODES:
        print(f"Starting E02 synthetic {mode}", flush=True)
        with (args.output / f"{mode}.log").open("w") as log:
            subprocess.run([sys.executable, "-m", __spec__.name, str(args.model_dir), str(args.payload),
                            str(args.output), "--mode", mode], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    recovery(args.output)


if __name__ == "__main__":
    main()
