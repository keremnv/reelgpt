"""Run bounded G1-derived recovery, training, and independent AMI checkpoint evaluation."""

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoProcessor, GenerationConfig

from experiments.ami.run import PROBES, transcript_cohorts
from experiments.gemma.e01.prepare import E01, G1, SUBSET, validate_inputs, verify_metadata
from experiments.gemma.validate import (
    adapter_digest, check_trainables, conversation, inject_adapter, json_digest, load_foundation,
    memory, negative_checks, optimizer_snapshot, read_json, save_state, snapshot, sync_time,
    verify_checkpoint,
)
from experiments.longitudinal.train_eval import resolve_eos_ids
from experiments.phase2.train_eval import evaluate_phase2, generate_batch_phase2, make_optimizer
from reelgpt.run import digest, write_json
from reelgpt.train import frozen_digest

SMOKE = ("smoke-reference", "smoke-save", "smoke-resume")
MODES = (*SMOKE, "training-gate", "seed-42", "seed-43", "evaluate")


class GemmaChatTokenizer:
    """Use the official processor's structured text messages with the Phase 2 evaluator."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    @property
    def padding_side(self):
        return self.tokenizer.padding_side

    @padding_side.setter
    def padding_side(self, side):
        self.tokenizer.padding_side = side

    def apply_chat_template(self, messages, **options):
        def structured(dialogue):
            return [{**m, "content": [{"type": "text", "text": m["content"]}]} for m in dialogue]

        dialogues = structured(messages) if isinstance(messages[0], dict) else [structured(m) for m in messages]
        return self.tokenizer.apply_chat_template(dialogues, enable_thinking=False, **options)


def contract_for(payload, manifest, arm, seed, examples):
    return {
        "source_revision": os.environ["REELGPT_SOURCE_REVISION"],
        "manifest_sha256": digest(payload / "manifest.json"),
        "model_revision": manifest["foundation"]["revision"], "dtype": "bfloat16", "attention": "eager",
        "seed": seed, "run_id": arm, "tokens_sha256": json_digest(examples),
        "torch_version": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "deterministic": True, "tf32": False, "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    }


def train(base, mode, payload, out, manifest, examples):
    g1 = read_json(G1)
    protocol = manifest["protocol"]
    smoke = mode in SMOKE
    seed = 42 if smoke else int(mode.rsplit("-", 1)[1])
    if smoke:
        # Longest four actual training windows, in chronological order, in an isolated adapter.
        rank = sorted(range(len(examples)), key=lambda i: (-len(examples[i]["input_ids"]), i))
        selected = sorted(rank[:protocol["smoke"]["windows"]])
        examples = [examples[i] for i in selected]
    else:
        selected = list(range(len(examples)))
    total, cut = len(examples), protocol["smoke"]["cut"]
    binding = contract_for(payload, manifest, "smoke" if smoke else f"gemma-e01-ami-chronological-s{seed}",
                           seed, examples)
    checkpoint = out / f"smoke-checkpoint-{cut}"
    resumed = mode == "smoke-resume"
    if resumed:
        verify_checkpoint(checkpoint, binding, cut)
        model = PeftModel.from_pretrained(base, checkpoint, is_trainable=True, local_files_only=True)
        targets = None
    else:
        model, targets = inject_adapter(base, g1["lora"], binding["model_revision"])
        if any(p.count_nonzero().item() for name, p in model.named_parameters() if ".lora_B." in name):
            raise ValueError("Initial adapter contribution differs from zero")
    names = check_trainables(model, g1["lora"]["expected_trainable_parameters"])
    optimizer = make_optimizer(model, g1["training"]["learning_rate"])
    if resumed:
        optimizer.load_state_dict(torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True))
        rng = torch.load(checkpoint / "rng.pt", map_location="cpu", weights_only=True)
        torch.set_rng_state(rng["cpu"])
        torch.cuda.set_rng_state(rng["cuda"])
    initial = snapshot(model, optimizer, examples)
    frozen = frozen_digest(model)
    start = cut if resumed else 0
    end = cut if mode == "smoke-save" else total
    midpoint = initial if resumed else None
    if not smoke:
        arm_dir = out / mode
        arm_dir.mkdir()
        save_state(model, optimizer, arm_dir / "step-0", binding, 0)
    steps = []
    torch.cuda.reset_peak_memory_stats()
    for offset in range(start, end):
        model.train()
        example = examples[offset]
        tensors = {key: torch.tensor([example[key]], device="cuda") for key in ("input_ids", "labels")}
        started = sync_time()
        optimizer.zero_grad(set_to_none=True)
        loss = model(**tensors, use_cache=False).loss
        loss.backward()
        optimizer.step()
        seconds = sync_time() - started
        nll = loss.item()
        if not math.isfinite(nll):
            raise ValueError(f"Non-finite training loss at step {offset + 1}")
        steps.append({"step": offset + 1, "source_exposure": selected[offset] + 1, "loss": nll,
                      "tokens": example["supervised_tokens"], "update_s": seconds})
        del loss, tensors
        if smoke and offset + 1 == cut:
            midpoint = snapshot(model, optimizer, examples)
        if not smoke and offset + 1 in protocol["checkpoints"]:
            save_state(model, optimizer, arm_dir / f"step-{offset + 1}", binding, offset + 1)
            write_json(arm_dir / "progress.json", {"steps": steps, "memory": memory()})
    training_memory = memory()
    if frozen != frozen_digest(model):
        raise ValueError("Frozen foundation parameters changed")
    if mode == "smoke-save":
        save_state(model, optimizer, checkpoint, binding, cut)
    if not smoke and (len(steps) != len(manifest["training_order"])
                      or sum(s["tokens"] for s in steps) != manifest["audit"]["training"]["supervised_tokens"]):
        raise ValueError("Actual training schedule differs from the frozen manifest")
    write_json(out / f"{mode}.json", {
        "contract": binding, "pid": os.getpid(), "trainable_names": names, "targets": targets,
        "foundation_sha256": frozen, "initial": initial, "midpoint": midpoint,
        "final": snapshot(model, optimizer, examples), "memory": training_memory, "steps": steps,
    })


def verify_smoke(output, protocol):
    ref, saved, resumed = (read_json(output / f"{mode}.json") for mode in SMOKE)
    cut = protocol["smoke"]["cut"]
    limit = protocol["smoke"]["peak_reserved_limit_gib"] * 1024**3

    def points(row):
        return [(p["step"], p["source_exposure"], p["loss"], p["tokens"]) for p in row["steps"]]

    checks = {
        "distinct_processes": len({r["pid"] for r in (ref, saved, resumed)}) == 3,
        "foundation_same": len({r["foundation_sha256"] for r in (ref, saved, resumed)}) == 1,
        "prefix_exact": ref["initial"] == saved["initial"] and ref["midpoint"] == saved["final"]
        and points(ref)[:cut] == points(saved),
        "resume_exact": resumed["initial"] == saved["final"] and resumed["final"] == ref["final"]
        and points(resumed) == points(ref)[cut:],
        "adamw_slots_and_step": resumed["initial"]["optimizer"]["steps"] == [cut]
        and resumed["initial"]["optimizer"]["slots"] == len(resumed["trainable_names"]),
        "adapter_changed": ref["initial"]["adapter_sha256"] != ref["final"]["adapter_sha256"],
        "longest_window_memory_passed": all(r["memory"]["gpu_peak_reserved_bytes"] <= limit
                                           for r in (ref, saved, resumed)),
    }
    checks.update(negative_checks(output / f"smoke-checkpoint-{cut}", saved["contract"], cut))
    write_json(output / "smoke-verification.json", checks)
    if not all(checks.values()):
        raise ValueError(f"E01 smoke gate failed: {checks}")


def paired_decode(model, tokenizer, spec, batch_size):
    subset = read_json(SUBSET)
    cases = {r["id"]: r for rows in spec["prompts"].values() for r in rows}
    prompts = [cases[key]["prompt"] for key in subset["prompt_ids"]]
    outcomes = {}
    for limit in subset["limits"]:
        config = GenerationConfig(max_new_tokens=limit, do_sample=False, pad_token_id=tokenizer.pad_token_id,
                                  eos_token_id=model.generation_config.eos_token_id)
        rows = generate_batch_phase2(
            model, tokenizer, prompts, system_message=spec["system_message"], is_chat_model=True,
            generation_config=config, eos_ids=resolve_eos_ids(model, tokenizer),
            device=torch.device("cuda"), batch_size=batch_size, preserve_raw=True,
        )
        outcomes[str(limit)] = [{"id": key, "truncated": not row["eos_terminated"] and row["reply_tokens"] == limit,
                                 **row} for key, row in zip(subset["prompt_ids"], rows, strict=True)]
    return outcomes


def decode_gate(model, processor, manifest, output):
    spec = read_json(PROBES)
    tokenizer = GemmaChatTokenizer(processor.tokenizer)
    prompts = [row["prompt"] for rows in spec["prompts"].values() for row in rows]
    sizes = []
    for prompt in prompts:
        msgs = conversation(prompt, spec["system_message"])
        official, = processor.apply_chat_template(msgs, tokenize=True, return_dict=True,
                                                   add_generation_prompt=True, enable_thinking=False)["input_ids"]
        training_evaluator = tokenizer.apply_chat_template(
            [{"role": "system", "content": spec["system_message"]}, {"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True, return_dict=False,
        )
        if official != training_evaluator:
            raise ValueError("Evaluator diverged from the official Gemma chat template")
        sizes.append(len(official))
    params = manifest["protocol"]["evaluation"]
    max_len = max(sizes) + max(params["long_decode"]["limits"])
    if max_len > manifest["model_context"]:
        raise ValueError("Long evaluation exceeds Gemma's context")
    torch.cuda.reset_peak_memory_stats()
    paired = paired_decode(model, tokenizer, spec, params["batch_size"])
    peak = memory()
    write_json(output / "decode-gate.json", {
        "max_chat_prompt_tokens": max(sizes), "max_context_tokens": max_len,
        "memory": peak, "base": paired, "settings": params,
    })
    if peak["gpu_peak_reserved_bytes"] > manifest["protocol"]["smoke"]["peak_reserved_limit_gib"] * 1024**3:
        raise ValueError("Long evaluation exceeds the preregistered L4 memory bound")


@torch.inference_mode()
def transcript_losses(model, schedule, heldout, train, held, exposure):
    model.eval()
    lookup = {r["experience_id"]: ex for r, ex in zip(schedule + heldout, train + held, strict=True)}
    result = {}
    for name, cohort in transcript_cohorts(schedule, heldout).items():
        rows = []
        for r in cohort:
            ex = lookup[r["experience_id"]]
            ids = torch.tensor([ex["input_ids"]], device="cuda")
            logits = model(ids, use_cache=False).logits[0, :-1].float()
            values = torch.nn.functional.cross_entropy(logits, ids[0, 1:], reduction="none")
            rows.append({
                "id": r["experience_id"], "seen": r.get("exposure_index", math.inf) <= exposure,
                "tokens": values.numel(), "nll_sum": values.sum().item(),
                "suffix_tokens": values[16:].numel(), "suffix_nll_sum": values[16:].sum().item(),
            })
        result[name] = rows
    return result


def evaluate(base, tokenizer, payload, output, manifest, schedule, heldout, train_examples, held_examples):
    spec = read_json(PROBES)
    protocol = manifest["protocol"]
    size = protocol["evaluation"]["batch_size"]
    target = output / "evaluation"
    target.mkdir()

    def save_eval(model, run, ordinal, path):
        evaluation = evaluate_phase2(model, tokenizer, spec, is_chat_model=True,
                                     batch_size=size, device=torch.device("cuda"))
        write_json(path, {
            "run": run, "exposure": ordinal, "chat": evaluation,
            "transcripts": transcript_losses(model, schedule, heldout, train_examples, held_examples, ordinal),
            "memory": memory(),
        })

    save_eval(base, "base", 0, target / "base.json")
    for seed in protocol["seeds"]:
        arm = f"seed-{seed}"
        binding = contract_for(payload, manifest, f"gemma-e01-ami-chronological-s{seed}", seed, train_examples)
        for ordinal in protocol["checkpoints"]:
            checkpoint = output / arm / f"step-{ordinal}"
            verify_checkpoint(checkpoint, binding, ordinal)
            state = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)["state"]
            steps = {int(v["step"].item()) for v in state.values()}
            if (ordinal and (steps != {ordinal} or len(state) != 16)) or (not ordinal and state):
                raise ValueError("Checkpoint AdamW state does not match exposure")
            model = PeftModel.from_pretrained(base, checkpoint, is_trainable=False, local_files_only=True)
            if ordinal == 0:
                if adapter_digest(model) != read_json(output / f"{arm}.json")["initial"]["adapter_sha256"]:
                    raise ValueError("Exposure-zero adapter reload differs")
            else:
                save_eval(model, arm, ordinal, target / f"{arm}-{ordinal}.json")
            if ordinal == len(schedule):
                write_json(target / f"{arm}-long.json", paired_decode(model, tokenizer, spec, size))
            base = model.unload()
            del model
            print(f"Checkpoint verified: {arm} exposure {ordinal}", flush=True)


def run(mode, model_dir, payload, output):
    torch.set_num_threads(2)
    torch.manual_seed(int(mode.rsplit("-", 1)[1]) if mode.startswith("seed-") else 42)
    training = mode in SMOKE or mode.startswith("seed-")
    torch.use_deterministic_algorithms(training)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("The worker has no native BF16 GPU")
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    manifest, schedule, heldout, train_examples, held_examples = validate_inputs(payload, processor.tokenizer)
    if verify_metadata(model_dir) != manifest["model_context"]:
        raise ValueError("Context limit changed")
    attention = "eager" if training else manifest["protocol"]["evaluation"]["attention"]
    base, load_s = load_foundation(model_dir, attention)
    write_json(output / f"{mode}-load.json", {"load_s": load_s, "memory": memory(), "attention": attention})
    if training:
        train(base, mode, payload, output, manifest, train_examples)
    elif mode == "training-gate":
        decode_gate(base, processor, manifest, output)
    else:
        evaluate(base, GemmaChatTokenizer(processor.tokenizer), payload, output, manifest,
                 schedule, heldout, train_examples, held_examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model_dir", "payload", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    if args.mode:
        run(**vars(args))
    else:
        protocol = read_json(E01)
        for mode in MODES:
            print(f"Starting E01 {mode}", flush=True)
            with (args.output / f"{mode}.log").open("w") as log:
                subprocess.run([sys.executable, "-m", __spec__.name, str(args.model_dir), str(args.payload),
                                str(args.output), "--mode", mode], check=True, stdout=log, stderr=subprocess.STDOUT,
                               env=dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8"))
            if mode == SMOKE[-1]:
                verify_smoke(args.output, protocol)
