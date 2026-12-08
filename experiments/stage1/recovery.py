"""Check raw sequential LoRA continuation across isolated Python processes."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from experiments.phase2.train_eval import build_phase2_training_example, make_optimizer, save_checkpoint_snapshot
from reelgpt.run import digest, write_json
from reelgpt.train import frozen_digest

TRAIN = (
    "Fog covered the ferry steps. The bell sounded twice.",
    "Rain filled the chipped blue bowl by the door.",
    "A fox crossed the road as the street lights came on.",
    "The baker left the warm rolls on the wooden bench.",
    "A second bell sounded while the ferry was still hidden.",
    "The blue bowl was dry again by lunchtime.",
)
PROBES = ("Fog covered the", "The blue bowl", "A kite rose")
CUT = 3
SEED = 1729
LR = 0.005
MODES = ("reference", "save", "adapter_only", "full")


class ByteTokenizer:
    pad_token_id = 256
    eos_token_id = 257

    def encode(self, text, *, add_special_tokens=False):
        return list(text.encode("utf-8"))


def data():
    tokenizer = ByteTokenizer()
    return [build_phase2_training_example(tokenizer, objective="raw", target_text=target,
                                         cue=None, system_message="", is_chat_model=False)
            for target in TRAIN]


def tensor_digest(tensors):
    h = hashlib.sha256()
    for tensor in tensors:
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def snapshot(model, optimizer, device):
    model.eval()
    with torch.inference_mode():
        probes = []
        for prompt in PROBES:
            ids = torch.tensor([[256, *prompt.encode()]], device=device)
            logits = model(ids).logits[:, -1]
            output = model.generate(ids, max_new_tokens=12, do_sample=False,
                                    use_cache=False, pad_token_id=256, eos_token_id=257)[0, ids.shape[1]:].tolist()
            probes.append({
                "prompt": prompt, "logit_sha256": tensor_digest([logits]), "tokens": output,
                "byte_decode": bytes(token for token in output if token < 256).decode(errors="replace"),
            })
    trainable = [param for param in model.parameters() if param.requires_grad]
    state = [optimizer.state[param] for param in trainable if param in optimizer.state]
    return {
        "adapter_sha256": tensor_digest(trainable), "probes": probes, "optimizer_slots": len(state),
        "optimizer_steps": sorted(set(int(s["step"].item()) for s in state)),
        "optimizer_sha256": tensor_digest(s[name] for s in state for name in ("step", "exp_avg", "exp_avg_sq")),
    }


def run(mode, device, out):
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    base = Qwen2ForCausalLM(Qwen2Config(vocab_size=258, hidden_size=48, intermediate_size=96,
                                       num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                       max_position_embeddings=128, pad_token_id=256, eos_token_id=257,
                                       bos_token_id=256, use_cache=False, attn_implementation="eager")).to(device)
    checkpoint = out / "checkpoint"
    end = CUT if mode == "save" else len(TRAIN)
    start = CUT if mode in ("adapter_only", "full") else 0
    if start:
        manifest = json.loads((checkpoint / "manifest.json").read_text())
        if manifest["step"] != CUT or manifest["training_sha256"] != training_digest():
            raise ValueError("Checkpoint schedule mismatch")
        for filename, expected in manifest["files"].items():
            if digest(checkpoint / filename) != expected:
                raise ValueError(f"Checkpoint checksum mismatch for {filename}")
        model = PeftModel.from_pretrained(base, checkpoint, is_trainable=True, local_files_only=True)
    else:
        model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], lora_dropout=0.0))
    optimizer = make_optimizer(model, LR)
    if mode == "full":
        optimizer.load_state_dict(torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True))
        rng = torch.load(checkpoint / "rng.pt", map_location="cpu", weights_only=True)
        torch.set_rng_state(rng["cpu"])
        if device == "cuda":
            torch.cuda.set_rng_state(rng["cuda"])
    base_digest = frozen_digest(model)
    initial = snapshot(model, optimizer, device)
    midpoint = initial if start else None
    losses = []
    for step, example in enumerate(data()[start:end], start + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        tensors = {k: torch.tensor([example[k]], device=device) for k in ("input_ids", "labels")}
        loss = model(**tensors).loss
        loss.backward()
        optimizer.step()
        losses.append({"step": step, "loss": loss.item(), "supervised_tokens": example["supervised_tokens"]})
        if step == CUT:
            midpoint = snapshot(model, optimizer, device)
    final = snapshot(model, optimizer, device)
    if base_digest != frozen_digest(model):
        raise RuntimeError("Frozen base changed")
    if mode == "save":
        save_checkpoint_snapshot(model, optimizer, checkpoint)
        torch.save({"cpu": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state() if device == "cuda" else None}, checkpoint / "rng.pt")
        write_json(checkpoint / "manifest.json", {
            "step": CUT, "training_sha256": training_digest(),
            "files": {name: digest(checkpoint / name) for name in (
                "adapter_config.json", "adapter_model.safetensors", "optimizer.pt", "rng.pt")},
        })
    write_json(out / f"{mode}.json", {
        "pid": os.getpid(), "mode": mode, "device": device, "seconds": time.monotonic() - started,
        "gpu_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else 0,
        "base_sha256": base_digest, "initial": initial, "midpoint": midpoint, "final": final, "losses": losses,
    })


def training_digest():
    return hashlib.sha256(json.dumps(TRAIN).encode()).hexdigest()


def compare(out, device):
    rows = {mode: json.loads((out / f"{mode}.json").read_text()) for mode in MODES}
    ref, save, adapter, full = (rows[mode] for mode in MODES)
    checks = {
        "four_distinct_processes": len({row["pid"] for row in rows.values()}) == 4,
        "same_base": len({row["base_sha256"] for row in rows.values()}) == 1,
        "reference_prefix_matches": ref["losses"][:CUT] == save["losses"] and ref["midpoint"] == save["final"],
        "adapter_weights_restored": adapter["initial"]["adapter_sha256"] == save["final"]["adapter_sha256"],
        "adapter_logits_restored": adapter["initial"]["probes"] == save["final"]["probes"],
        "adapter_only_has_cold_optimizer": adapter["initial"]["optimizer_slots"] == 0,
        "optimizer_and_adapter_restored": full["initial"] == save["final"],
        "optimizer_resume_matches_reference": full["losses"] == ref["losses"][CUT:] and full["final"] == ref["final"],
        "cold_optimizer_changes_final_adapter": adapter["final"]["adapter_sha256"] != ref["final"]["adapter_sha256"],
    }
    write_json(out / "summary.json", {
        "device": device, "checks": checks, "seed": SEED, "lr": LR, "objective": "raw",
        "fixture": list(TRAIN), "fixture_sha256": training_digest(), "cut": CUT,
        "supervised_tokens": sum(example["supervised_tokens"] for example in data()),
        "steps": len(TRAIN), "results": rows,
    })
    if not all(checks.values()):
        raise RuntimeError(f"Recovery comparison failed: {checks}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    if args.mode:
        run(args.mode, args.device, args.output)
        return
    args.output.mkdir(parents=True)
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")
    for mode in MODES:
        subprocess.run([sys.executable, "-m", __spec__.name, str(args.output), "--device", args.device,
                        "--mode", mode], env=env, check=True)
    compare(args.output, args.device)


if __name__ == "__main__":
    main()
