"""Run text inference and exact sequential LoRA recovery on Gemma 4 E2B IT."""

import argparse
import hashlib
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import GenerationConfig

from experiments.phase2.train_eval import build_phase2_training_example, make_optimizer, save_checkpoint_snapshot
from reelgpt.run import digest, write_json
from reelgpt.train import frozen_digest

STATE_FILES = {"adapter_config.json", "adapter_model.safetensors", "optimizer.pt", "rng.pt"}
MODES = ("g0", "reference", "save", "resume", "inference")


def read_json(path):
    return json.loads(path.read_text())


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def tensor_digest(named_tensors):
    checksum = hashlib.sha256()
    for name, tensor in named_tensors:
        checksum.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}\n".encode())
        checksum.update(memoryview(tensor.detach().reshape(-1).view(torch.uint8).cpu().numpy()))
    return checksum.hexdigest()


def adapter_digest(model):
    return tensor_digest((name, tensor) for name, tensor in model.named_parameters() if ".lora_" in name)


def optimizer_snapshot(model, optimizer):
    slots = [(name, optimizer.state[p]) for name, p in model.named_parameters() if p in optimizer.state]
    return {
        "slots": len(slots),
        "steps": sorted({int(slot["step"].item()) for _, slot in slots}),
        "step_sha256": tensor_digest((name, slot["step"]) for name, slot in slots),
        "first_moments_sha256": tensor_digest((name, slot["exp_avg"]) for name, slot in slots),
        "second_moments_sha256": tensor_digest((name, slot["exp_avg_sq"]) for name, slot in slots),
    }


def verify_checkpoint(path, contract, next_ordinal):
    manifest = read_json(path / "manifest.json")
    if manifest["contract"] != contract or manifest["next_ordinal"] != next_ordinal:
        raise ValueError("Checkpoint model, run or cursor mismatch")
    files = manifest["files"]
    if set(files) != STATE_FILES:
        raise ValueError("Checkpoint state file list mismatch")
    for name, expected in files.items():
        if not (path / name).is_file():
            raise ValueError(f"Missing checkpoint file: {name}")
        if digest(path / name) != expected:
            raise ValueError(f"Checkpoint checksum mismatch: {name}")
    return manifest


def negative_checks(checkpoint, contract, cut):
    checks = {}

    def rejected(path, binding, cause):
        try:
            verify_checkpoint(path, binding, cut)
        except (FileNotFoundError, ValueError) as err:
            return cause in str(err)
        return False

    with tempfile.TemporaryDirectory(dir=checkpoint.parent) as folder:
        scratch = Path(folder) / "checkpoint"
        checks["missing_checkpoint_rejected"] = rejected(scratch, contract, "manifest.json")
        shutil.copytree(checkpoint, scratch)
        checks["incompatible_revision_rejected"] = rejected(
            scratch, {**contract, "model_revision": "different"}, "cursor mismatch",
        )
        (scratch / "optimizer.pt").unlink()
        checks["missing_optimizer_rejected"] = rejected(scratch, contract, "Missing checkpoint file: optimizer.pt")
        (scratch / "optimizer.pt").write_bytes(b"not the saved state")
        checks["incorrect_hash_rejected"] = rejected(scratch, contract, "checksum mismatch: optimizer.pt")
    return checks


def save_state(model, optimizer, checkpoint, contract, next_ordinal):
    with tempfile.TemporaryDirectory(dir=checkpoint.parent) as folder:
        staged = Path(folder) / "state"
        save_checkpoint_snapshot(model, optimizer, staged)
        device = next(model.parameters()).device
        torch.save({"cpu": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}, staged / "rng.pt")
        files = {name: digest(staged / name) for name in sorted(STATE_FILES)}
        write_json(staged / "manifest.json", {
            "contract": contract, "next_ordinal": next_ordinal, "files": files,
        })
        verify_checkpoint(staged, contract, next_ordinal)
        staged.rename(checkpoint)


def train_examples(tokenizer, spec):
    examples = []
    for text in spec["fixture"]:
        example = build_phase2_training_example(
            tokenizer, objective="raw", target_text=text, cue=None, system_message="",
            max_target_tokens=spec["max_target_tokens"],
            raw_boundary_ids=(tokenizer.bos_token_id, tokenizer.eos_token_id),
        )
        if example["target_text_tokens"] != len(tokenizer.encode(text, add_special_tokens=False)):
            raise ValueError("Controlled fixture exceeds the target token limit")
        examples.append(example)
    return examples


def inject_adapter(base, spec, revision):
    language_model = base.model.language_model
    config = language_model.config
    modules = dict(base.named_modules())
    targets = []
    expected_parameters = 0
    for layer in spec["layers"]:
        for projection in spec["projections"]:
            name = f"model.language_model.layers.{layer}.self_attn.{projection}"
            module = modules.get(name)
            if not isinstance(module, torch.nn.Linear):
                raise ValueError(f"Missing text linear projection: {name}")
            targets.append(name)
            expected_parameters += spec["rank"] * (module.in_features + module.out_features)
    if expected_parameters != spec["expected_trainable_parameters"]:
        raise ValueError("Gemma projection shape or parameter budget changed")
    model = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM", r=spec["rank"], lora_alpha=spec["alpha"], lora_dropout=spec["dropout"],
        target_modules=targets, bias="none", init_lora_weights=True, revision=revision,
    ))
    return model, {"target_modules": targets, "expected_trainable_parameters": expected_parameters,
                   "layer_types": [config.layer_types[i] for i in spec["layers"]],
                   "kv_shared_layers": config.num_kv_shared_layers}


def check_trainables(model, expected):
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if any(".lora_" not in name or p.dtype != torch.float32 for name, p in trainable):
        raise ValueError("Unexpected trainable non-LoRA or non-FP32 tensor")
    if sum(p.numel() for _, p in trainable) != expected:
        raise ValueError("Unexpected trainable parameter count")
    return [name for name, _ in trainable]


def memory():
    return {
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "host_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def load_foundation(checkpoint, attention):
    from transformers import AutoModelForMultimodalLM

    before = sync_time()
    model, info = AutoModelForMultimodalLM.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation=attention, output_loading_info=True,
    )
    seconds = sync_time() - before
    if model.__class__.__name__ != "Gemma4ForConditionalGeneration" or any(info.values()):
        raise RuntimeError(f"Foundation did not load exactly: {info}")
    model.requires_grad_(False)
    model.eval()
    return model, seconds


def conversation(prompt, system):
    return [{"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "text", "text": prompt}]}]


def chat_inputs(processor, prompt, system):
    messages = conversation(prompt, system)
    settings = {"add_generation_prompt": True, "enable_thinking": False}
    rendered = processor.apply_chat_template(messages, tokenize=False, **settings)
    processed = processor.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors="pt", **settings)
    tokenizer = processor.tokenizer
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    if ids != processed["input_ids"][0].tolist() or ids[0] != tokenizer.bos_token_id:
        raise ValueError("Processor and official tokenizer chat-template outputs disagree")
    if set(processed) - {"input_ids", "attention_mask", "mm_token_type_ids"}:
        raise ValueError(f"Unexpected processor outputs for text-only input: {list(processed)}")
    if "mm_token_type_ids" in processed and torch.any(processed["mm_token_type_ids"]):
        raise ValueError("Text-only prompt contains a multimodal token type")
    return {name: value.to("cuda") for name, value in processed.items()}, rendered


class FirstToken:
    def __init__(self):
        self.prompt_seen = False
        self.when = None

    def put(self, _):
        if self.prompt_seen and self.when is None:
            self.when = time.perf_counter()
        self.prompt_seen = True

    def end(self):
        pass


@torch.inference_mode()
def generate(model, processor, prompt, spec, max_new_tokens):
    inputs, rendered = chat_inputs(processor, prompt, spec["system"])
    tokenizer = processor.tokenizer
    prefix = inputs["input_ids"].shape[-1]
    # Prefill and end-to-end generation are separate timed passes.
    start = sync_time()
    prefill = model(**inputs, use_cache=True, logits_to_keep=1)
    prefill_seconds = sync_time() - start
    del prefill
    eos = model.generation_config.eos_token_id
    limit = GenerationConfig(
        max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
        bos_token_id=tokenizer.bos_token_id, eos_token_id=eos, pad_token_id=tokenizer.pad_token_id,
    )
    first = FirstToken()
    start = sync_time()
    output = model.generate(**inputs, generation_config=limit, streamer=first)
    ended = sync_time()
    ids = output[0, prefix:].tolist()
    if not ids or first.when is None:
        raise RuntimeError("No generated tokens")
    eos_ids = eos if isinstance(eos, list) else [eos]
    return {
        "prompt": prompt, "rendered": rendered, "input_ids": inputs["input_ids"][0].tolist(),
        "output_ids": ids, "text": tokenizer.decode(ids, skip_special_tokens=True),
        "prompt_tokens": prefix, "generated_tokens": len(ids), "max_new_tokens": max_new_tokens,
        "eos": ids[-1] in eos_ids, "truncated": len(ids) == max_new_tokens and ids[-1] not in eos_ids,
        "prefill_s": prefill_seconds, "prompt_tokens_per_s": prefix / prefill_seconds,
        "first_token_s": first.when - start, "generation_s": ended - start,
        "decode_tokens_per_s": (len(ids) - 1) / (ended - first.when) if len(ids) > 1 else None,
    }


@torch.inference_mode()
def probe_logits(model, examples):
    rows = []
    model.eval()
    for ordinal in (0, len(examples) - 1):
        ids = torch.tensor([examples[ordinal]["input_ids"][:8]], device=next(model.parameters()).device)
        logits = model(input_ids=ids, logits_to_keep=1, use_cache=False).logits
        rows.append(tensor_digest([("logits", logits)]))
    return rows


def snapshot(model, optimizer, examples):
    return {
        "adapter_sha256": adapter_digest(model),
        "optimizer": optimizer_snapshot(model, optimizer),
        "probe_logits_sha256": probe_logits(model, examples),
    }


def run_training(mode, base, processor, protocol, contract, output, *, loss_fn=None):
    spec = protocol["training"]
    cut = spec["cut"]
    examples = train_examples(processor.tokenizer, spec)
    contract["tokens_sha256"] = json_digest(examples)
    contract["fixture_sha256"] = json_digest(spec["fixture"])
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    checkpoint = checkpoints / "step-3"
    lora = protocol["lora"]
    resumed = mode == "resume"
    revision = contract["model_revision"]
    if resumed:
        verify_checkpoint(checkpoint, contract, cut)
        model = PeftModel.from_pretrained(base, checkpoint, is_trainable=True, local_files_only=True)
        target_info = None
    else:
        model, target_info = inject_adapter(base, lora, revision)
    trainable_names = check_trainables(model, lora["expected_trainable_parameters"])
    if not resumed and any(p.count_nonzero().item() for name, p in model.named_parameters() if ".lora_B." in name):
        raise RuntimeError("The untrained adapter does not start with a zero contribution")
    optimizer = make_optimizer(model, spec["learning_rate"])
    device = next(model.parameters()).device
    on_cuda = device.type == "cuda"
    sample_time = sync_time if on_cuda else time.perf_counter
    if resumed:
        optimizer.load_state_dict(torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True))
        rng = torch.load(checkpoint / "rng.pt", map_location="cpu", weights_only=True)
        torch.set_rng_state(rng["cpu"])
        if on_cuda:
            torch.cuda.set_rng_state(rng["cuda"], device)
    frozen_before = frozen_digest(model)
    initial = snapshot(model, optimizer, examples)
    midpoint = initial if resumed else None
    start = cut if resumed else 0
    end = cut if mode == "save" else len(examples)
    steps = []
    if on_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    for ordinal in range(start, end):
        model.train()
        example = examples[ordinal]
        inputs = {key: torch.tensor([example[key]], device=device) for key in ("input_ids", "labels")}
        t0 = sample_time()
        optimizer.zero_grad(set_to_none=True)
        loss = model(**inputs, use_cache=False).loss if loss_fn is None else loss_fn(model, **inputs)
        loss.backward()
        optimizer.step()
        seconds = sample_time() - t0
        value = loss.item()
        if not math.isfinite(value):
            raise RuntimeError(f"Non-finite training loss at exposure {ordinal + 1}")
        steps.append({"step": ordinal + 1, "loss": value, "seconds": seconds,
                      "supervised_tokens": example["supervised_tokens"]})
        del loss, inputs
        if ordinal + 1 == cut:
            midpoint = snapshot(model, optimizer, examples)
    training_memory = memory() if on_cuda else {"host_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    final = snapshot(model, optimizer, examples)
    frozen_after = frozen_digest(model)
    if frozen_before != frozen_after:
        raise RuntimeError("Foundation parameters changed")
    if mode == "save":
        save_state(model, optimizer, checkpoint, contract, cut)
    if mode == "resume":
        save_state(model, optimizer, checkpoints / "step-6", contract, len(examples))
    return {
        "contract": contract, "frozen_sha256": frozen_after, "initial": initial,
        "midpoint": midpoint, "final": final, "steps": steps, "training_memory": training_memory,
        "trainable_names": trainable_names, "target_info": target_info,
        "optimizer_settings": {key: value for key, value in optimizer.param_groups[0].items() if key != "params"},
    }


def worker(mode, path, protocol_path, output):
    from transformers import AutoProcessor

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("This protocol needs a BF16-capable NVIDIA GPU")
    started = time.perf_counter()
    torch.set_num_threads(2)
    protocol = read_json(protocol_path)
    spec = protocol["training"]
    torch.manual_seed(spec["seed"])
    torch.use_deterministic_algorithms(mode != "g0")
    torch.backends.cuda.matmul.allow_tf32 = False
    processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    tokenizer = processor.tokenizer
    attention = protocol["chat"]["attention"] if mode == "g0" else spec["attention"]
    torch.cuda.reset_peak_memory_stats()
    base, load_s = load_foundation(path, attention)
    contract = {
        "git_revision": os.environ["REELGPT_SOURCE_REVISION"],
        "model_id": protocol["foundation"]["id"], "model_revision": protocol["foundation"]["revision"],
        "model_assets_manifest_sha256": digest(Path("infra/gemma/model.sha256")),
        "protocol_sha256": digest(protocol_path), "dtype": str(base.dtype), "attention": attention,
        "torch_version": torch.__version__,
    }
    row = {
        "device": torch.cuda.get_device_name(), "pid": os.getpid(), "mode": mode,
        "model_class": base.__class__.__name__, "model_parameters": sum(p.numel() for p in base.parameters()),
        "processor_class": processor.__class__.__name__, "tokenizer_class": tokenizer.__class__.__name__,
        "bos": tokenizer.bos_token_id, "eos": tokenizer.eos_token_id, "pad": tokenizer.pad_token_id,
        "generation_eos": base.generation_config.eos_token_id,
        "foundation_load_s": load_s, "foundation_load_memory": memory(), "contract": contract,
    }
    write_json(output / f"{mode}-load.json", row)
    if mode == "g0":
        chat = protocol["chat"]
        generate(base, processor, chat["prompts"][0], chat, 4)
        row["prompts"] = [generate(base, processor, prompt, chat, chat["max_new_tokens"]) for prompt in chat["prompts"]]
    elif mode == "inference":
        examples = train_examples(tokenizer, spec)
        contract["tokens_sha256"] = json_digest(examples)
        contract["fixture_sha256"] = json_digest(spec["fixture"])
        checkpoint = output / "checkpoints" / "step-6"
        verify_checkpoint(checkpoint, contract, len(examples))
        model = PeftModel.from_pretrained(base, checkpoint, is_trainable=False, local_files_only=True)
        model.eval()
        if any(p.requires_grad for p in model.parameters()):
            raise RuntimeError("Inference model unexpectedly has trainable parameters")
        chat = protocol["chat"]
        row.update({"adapter_sha256": adapter_digest(model), "probe_logits_sha256": probe_logits(model, examples),
                    "generation": generate(model, processor, chat["prompts"][0], chat, chat["max_new_tokens"])})
    else:
        row.update(run_training(mode, base, processor, protocol, contract, output))
    row.update({"process_s": time.perf_counter() - started, **memory()})
    write_json(output / f"{mode}.json", row)


def compare(output, protocol):
    rows = {mode: read_json(output / f"{mode}.json") for mode in MODES}
    reference, saved, resumed, inference = (rows[mode] for mode in MODES[1:])
    cut = protocol["training"]["cut"]
    expected = protocol["lora"]["expected_trainable_parameters"]

    def trajectory(steps):
        return [(step["step"], step["loss"], step["supervised_tokens"]) for step in steps]

    checks = {
        "five_distinct_processes": len({row["pid"] for row in rows.values()}) == len(MODES),
        "g0_all_chat_replies_nonempty": all(p["text"].strip() for p in rows["g0"]["prompts"]),
        "base_frozen_and_identical": len({row["frozen_sha256"] for row in (reference, saved, resumed)}) == 1,
        "initial_optimizer_empty": reference["initial"]["optimizer"]["slots"] == 0,
        "adapter_changed": reference["initial"]["adapter_sha256"] != reference["final"]["adapter_sha256"],
        "parameter_count_verified": reference["target_info"]["expected_trainable_parameters"] == expected,
        "initial_adapter_and_reference_prefix_match": (
            reference["initial"] == saved["initial"]
            and trajectory(reference["steps"][:cut]) == trajectory(saved["steps"])
            and reference["midpoint"] == saved["final"]
        ),
        "adapter_restored": saved["final"]["adapter_sha256"] == resumed["initial"]["adapter_sha256"],
        "optimizer_counters_and_both_moments_restored": (
            saved["final"]["optimizer"] == resumed["initial"]["optimizer"]
            and resumed["initial"]["optimizer"]["steps"] == [cut]
            and resumed["initial"]["optimizer"]["slots"] == len(resumed["trainable_names"])
        ),
        "resume_matches_uninterrupted_exactly": (
            trajectory(reference["steps"][cut:]) == trajectory(resumed["steps"])
            and reference["final"] == resumed["final"]
            and resumed["final"]["optimizer"]["steps"] == [len(protocol["training"]["fixture"])]
        ),
        "fresh_inference_checkpoint_exact": all(
            inference[key] == resumed["final"][key] for key in ("adapter_sha256", "probe_logits_sha256")
        ),
    }
    checks.update(negative_checks(output / "checkpoints" / "step-3", saved["contract"], cut))
    write_json(output / "summary.json", {
        "checks": checks, "comparison": protocol["training"]["comparison"],
        "g0": {"prompts": len(rows["g0"]["prompts"]), "nonempty": sum(bool(p["text"].strip()) for p in rows["g0"]["prompts"])},
        "steps": len(reference["steps"]),
        "supervised_tokens": sum(step["supervised_tokens"] for step in reference["steps"]),
        "update_s": sum(step["seconds"] for step in reference["steps"]),
        "checkpoints": {str(step): {
            "manifest_sha256": digest(output / "checkpoints" / f"step-{step}" / "manifest.json"),
            "files": read_json(output / "checkpoints" / f"step-{step}" / "manifest.json")["files"],
        } for step in (cut, len(protocol["training"]["fixture"]))},
    })
    if not all(checks.values()):
        raise RuntimeError(f"Gemma validation failed: {[name for name, ok in checks.items() if not ok]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    if args.mode:
        worker(args.mode, args.checkpoint, args.protocol, args.output)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")
    for mode in MODES:
        print(f"Starting {mode}", flush=True)
        with (args.output / f"{mode}.log").open("w") as log:
            subprocess.run([
                sys.executable, "-m", __spec__.name, str(args.checkpoint), str(args.protocol),
                str(args.output), "--mode", mode,
            ], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    compare(args.output, read_json(args.protocol))


if __name__ == "__main__":
    main()
