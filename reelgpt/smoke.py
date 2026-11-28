"""Exercise adapter save, reload and context-free evaluation on synthetic tokens."""

import argparse
import json
import os
import resource
import shutil
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import GPT2Config, GPT2LMHeadModel

from reelgpt.run import digest, write_json


def make_base():
    return GPT2LMHeadModel(GPT2Config(
        vocab_size=32, n_positions=32, n_embd=32, n_layer=2, n_head=2,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
        attn_pdrop=0, embd_pdrop=0, resid_pdrop=0,
    ))


@torch.inference_mode()
def probe(model, prompts):
    model.eval()
    records = []
    for prompt in prompts:
        scores = model(prompt, use_cache=False).logits[0, -1].float().cpu()
        continuation = model.generate(prompt, max_new_tokens=4, do_sample=False)
        records.append({
            "next_token_logits": scores.tolist(),
            "completion": continuation[0, prompt.shape[1]:].tolist(),
        })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    run = Path(os.environ["REELGPT_RUN"])
    config = json.loads((run / "config.json").read_text())
    torch.set_num_threads(1)
    torch.manual_seed(config["seed"])
    device = torch.device(config["hardware"]["device"])
    prompts = [
        torch.tensor([tokens], device=device)
        for tokens in json.loads((run / "inputs/probes.json").read_text())
    ]
    adapter = run / "adapter"
    if args.evaluate_only:
        for directory, files in {
            "base": ("config.json", "model.safetensors"),
            "adapter": ("adapter_config.json", "adapter_model.safetensors"),
        }.items():
            target = run / directory
            target.mkdir()
            for filename in files:
                shutil.copyfile(run / "inputs" / filename, target / filename)
        base = GPT2LMHeadModel.from_pretrained(run / "base", local_files_only=True)
        model = PeftModel.from_pretrained(base.to(device), adapter)
        write_json(run / "evaluation.json", probe(model, prompts))
        return

    base = make_base().to(device)
    base.save_pretrained(run / "base")
    before = probe(base, prompts)
    model = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM", r=2, lora_alpha=4, target_modules=["c_attn"],
        fan_in_fan_out=True,
    ))
    model.train()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=config["settings"]["lr"],
    )
    records = json.loads((run / "inputs/tokens.json").read_text())
    training = torch.tensor(records["training"], device=device)
    losses = []
    for _ in range(config["settings"]["steps"]):
        optimizer.zero_grad(set_to_none=True)
        loss = model(training, labels=training, use_cache=False).loss
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
    expected = probe(model, prompts)
    del model, base, optimizer, loss
    restored_base = GPT2LMHeadModel.from_pretrained(run / "base", local_files_only=True)
    restored = PeftModel.from_pretrained(restored_base.to(device), adapter)
    after = probe(restored, prompts)
    if after != expected or before == after:
        raise RuntimeError("The reloaded adapter must reproduce changed predictions")
    write_json(run / "evaluation.json", {"base": before, "adapter": after})
    write_json(run / "metrics.json", {
        "loss": losses,
        "base_sha256": digest(run / "base/model.safetensors"),
        "adapter_sha256": digest(adapter / "adapter_model.safetensors"),
        "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "cuda_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
    })


if __name__ == "__main__":
    main()
