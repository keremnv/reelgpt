"""Run a bounded PEFT LoRA workload in a ReelGPT run directory."""

import hashlib
import json
import os
import random
import resource
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from reelgpt.chat import MODEL_ID, REVISION, SYSTEM_MESSAGE, reply
from reelgpt.run import digest, write_json


def frozen_digest(model):
    checksum = hashlib.sha256()
    for name, tensor in model.named_parameters():
        if tensor.requires_grad:
            continue
        checksum.update(name.encode() + b"\0")
        checksum.update(memoryview(tensor.detach().contiguous().view(torch.uint8).cpu().numpy()))
    return checksum.hexdigest()


@torch.inference_mode()
def probe_logits(model, inputs):
    return model(**inputs, use_cache=False).logits[0, -1].float().cpu()


def distillation_ids(tokenizer, record, sequence_length):
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": record["prompt"]}],
        tokenize=True, add_generation_prompt=True,
    )
    answer = tokenizer.encode(record["answer"], add_special_tokens=False) + [tokenizer.eos_token_id]
    answer = answer[:sequence_length - len(prompt)]
    if len(prompt) >= sequence_length or not answer:
        raise ValueError("Distillation sequence length must allow at least one answer token")
    return prompt + answer, [-100] * len(prompt) + answer


def batch_inputs(tokenizer, examples, sequence_length, device):
    if isinstance(examples[0], str):
        inputs = tokenizer(
            [text + tokenizer.eos_token for text in examples], return_tensors="pt",
            padding=True, truncation=True, max_length=sequence_length,
        ).to(device)
        labels = inputs["input_ids"].masked_fill(inputs["attention_mask"] == 0, -100)
        return inputs, labels
    records = [distillation_ids(tokenizer, item, sequence_length) for item in examples]
    inputs = tokenizer.pad({"input_ids": [ids for ids, _ in records]}, return_tensors="pt").to(device)
    width = inputs["input_ids"].shape[1]
    labels = torch.tensor([labels + [-100] * (width - len(labels)) for _, labels in records], device=device)
    return inputs, labels


def main():
    run = Path(os.environ["REELGPT_RUN"])
    config = json.loads((run / "config.json").read_text())
    if config["base"] != {"id": MODEL_ID, "revision": REVISION}:
        raise ValueError("This workload requires the pinned v0.1 base and tokenizer")
    settings = config["settings"]
    run_inputs = run / "inputs"
    dataset = json.loads((run_inputs / "dataset.json").read_text())
    probes = json.loads((run_inputs / "probes.json").read_text())
    if not isinstance(probes, list) or not probes or not all(isinstance(x, str) and x.strip() for x in probes):
        raise ValueError("Expected non-blank held-out probes")
    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Expected a non-empty dataset")
    raw_text = all(isinstance(x, str) and x.strip() for x in dataset)
    teacher_pairs = all(
        isinstance(x, dict) and all(isinstance(x.get(k), str) and x[k].strip() for k in ("prompt", "answer"))
        for x in dataset
    )
    if not (raw_text or teacher_pairs):
        raise ValueError("Use a dataset of strings or a dataset of prompt/answer pairs")

    device = torch.device(config["hardware"]["device"])
    torch.manual_seed(config["seed"])
    sampler = random.Random(config["seed"])
    started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.bfloat16, use_safetensors=True,
    ).to(device)
    frozen_base = {name: tensor for name, tensor in base.named_parameters()}
    if config.get("parent_run"):
        parent = json.loads((run_inputs / "adapter_config.json").read_text())
        if (
            parent.get("base_model_name_or_path") != MODEL_ID or parent.get("revision") != REVISION
            or parent.get("r") != settings["rank"] or parent.get("lora_alpha") != settings["alpha"]
            or set(parent.get("target_modules", [])) != set(settings["target_modules"])
            or not (run_inputs / "adapter_model.safetensors").is_file()
        ):
            raise ValueError("Starting adapter must match the pinned base and declared LoRA settings")
        model = PeftModel.from_pretrained(base, run_inputs, is_trainable=True, local_files_only=True)
    else:
        model = get_peft_model(base, LoraConfig(
            task_type="CAUSAL_LM", r=settings["rank"], lora_alpha=settings["alpha"],
            target_modules=settings["target_modules"], revision=REVISION,
        ))
    trainable = [param for param in model.parameters() if param.requires_grad]
    if not trainable or any(tensor.requires_grad for tensor in frozen_base.values()):
        raise RuntimeError("Expected trainable deltas with a frozen base")
    before_hash = frozen_digest(model)
    load_seconds = time.monotonic() - started
    initial = tokenizer(probes[0], return_tensors="pt").to(device)
    model.eval()
    before = probe_logits(model, initial)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    optimizer = torch.optim.AdamW(trainable, lr=settings["lr"])
    model.train()
    losses = []
    started = time.monotonic()
    for _ in range(settings["steps"]):
        examples = sampler.choices(dataset, k=settings["batch_size"])
        inputs, labels = batch_inputs(tokenizer, examples, settings["sequence_length"], device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(**inputs, labels=labels, use_cache=False).loss
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    training_seconds = time.monotonic() - started
    train_peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    after_hash = frozen_digest(model)
    if before_hash != after_hash:
        raise RuntimeError("Frozen base parameters changed")
    model.eval()
    after = probe_logits(model, initial)
    adapter = run / "adapter"
    model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)

    # Keep the chat formatting identical to the standalone evaluation command.
    generation = GenerationConfig(
        max_new_tokens=32, do_sample=False,
        eos_token_id=base.generation_config.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    started = time.monotonic()
    records = [{"message": probe, "reply": reply(model, tokenizer, generation, probe, device=device)} for probe in probes]
    inference_seconds = time.monotonic() - started
    write_json(run / "evaluation.json", {
        "replies": records,
        "probe_max_absolute_logit_delta": (before - after).abs().max().item(),
        "decoding_max_new_tokens": generation.max_new_tokens,
    })
    write_json(run / "metrics.json", {
        "loss": losses,
        "dtype": "bfloat16",
        "trainable_parameters": sum(param.numel() for param in trainable),
        "frozen_before_sha256": before_hash,
        "frozen_after_sha256": after_hash,
        "adapter_sha256": {
            name: digest(adapter / name)
            for name in ("adapter_config.json", "adapter_model.safetensors")
        },
        "load_and_initial_hash_seconds": load_seconds,
        "training_seconds": training_seconds,
        "inference_seconds": inference_seconds,
        "inference_prompt_count": len(probes),
        "training_peak_cuda_allocated_bytes": train_peak,
        "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
    })


if __name__ == "__main__":
    main()
