"""Exercise the loss gate on a tiny, randomly initialised Gemma 4 on CPU."""

import argparse
from functools import partial
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import torch
from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig

from experiments.gemma.e02.equivalence import compare
from experiments.gemma.e02.memory_worker import recovery
from experiments.gemma.e02.prepare_memory import PROTOCOL
from experiments.gemma.e01.prepare import G1
from experiments.gemma.validate import inject_adapter, read_json, run_training
from experiments.phase2.train_eval import make_optimizer
from reelgpt.gemma_loss import gemma_causal_loss
from reelgpt.run import digest, write_json
from reelgpt.train import frozen_digest

TINY_LORA = {"layers": [1], "projections": ["q_proj", "o_proj"], "rank": 4, "alpha": 8, "dropout": 0,
             "expected_trainable_parameters": 512}
RECOVERY_MODES = ("reference", "save", "resume")


def tiny_foundation(seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    text = Gemma4TextConfig(
        vocab_size=512, vocab_size_per_layer_input=512, hidden_size=32, intermediate_size=64,
        hidden_size_per_layer_input=4, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, global_head_dim=8, num_kv_shared_layers=0,
        layer_types=["sliding_attention", "full_attention"], final_logit_softcapping=30.0,
    )
    config = Gemma4Config(text_config=text)
    config._attn_implementation = "eager"
    base = Gemma4ForConditionalGeneration(config).to(torch.bfloat16)
    base.requires_grad_(False)
    return base


def validate(output):
    spec = read_json(PROTOCOL)
    model, _ = inject_adapter(tiny_foundation(spec["seed"]), TINY_LORA, "synthetic")
    model.train()
    frozen = frozen_digest(model)
    optimizer = make_optimizer(model, 0.0003)
    cases = []
    for case, length in enumerate(spec["comparison_lengths"]):
        ids = torch.randint(3, 512, (1, length))
        ids[0, 0], ids[0, -1] = 2, 1
        labels = ids.clone()
        labels[0, 0] = -100
        attention = torch.ones_like(ids)
        if case in (1, 3):
            labels[0, 7:13] = -100
        if case == 2:
            ids[0, -8:] = 0
            labels[0, -8:] = -100
            attention[0, -8:] = 0
        cases.append({"length": length, **compare(model, optimizer,
                     {"input_ids": ids, "labels": labels, "attention_mask": attention},
                     spec["chunk_tokens"], spec["tolerances"])})
    unchanged = frozen == frozen_digest(model)
    passed = unchanged and all(row["passed"] for row in cases)
    write_json(output, {"mode": "tiny_untrained_Gemma4_bfloat16_CPU", "torch": str(torch.__version__),
                        "tolerances": spec["tolerances"], "foundation_unchanged": unchanged,
                        "cases": cases, "passed": passed})
    if not passed:
        raise RuntimeError("CPU equivalence gate failed")


def recovery_worker(output, mode):
    spec = read_json(PROTOCOL)
    protocol = {**read_json(G1), "lora": TINY_LORA}
    tokenizer = SimpleNamespace(bos_token_id=2, eos_token_id=1, pad_token_id=0,
                                encode=lambda text, add_special_tokens=False: [3 + ord(c) % 509 for c in text])
    contract = {"model_revision": "tiny-random-cpu-gemma4", "loss_path": spec["loss"],
                "chunk_tokens": spec["chunk_tokens"], "protocol_sha256": digest(PROTOCOL),
                "deterministic": True, "dtype": "bfloat16", "seed": spec["seed"]}
    run = run_training(mode, tiny_foundation(spec["seed"]), SimpleNamespace(tokenizer=tokenizer),
                       protocol, contract, output, loss_fn=partial(gemma_causal_loss, chunk_tokens=spec["chunk_tokens"]))
    write_json(output / f"{mode}.json", {"pid": os.getpid(), **run})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--recovery", action="store_true")
    parser.add_argument("--mode", choices=RECOVERY_MODES)
    args = parser.parse_args()
    if args.mode:
        recovery_worker(args.output, args.mode)
    elif args.recovery:
        args.output.mkdir(mode=0o700)
        for mode in RECOVERY_MODES:
            subprocess.run([sys.executable, "-m", __spec__.name, str(args.output), "--mode", mode], check=True)
        recovery(args.output, expected_slots=4)
    else:
        validate(args.output)


if __name__ == "__main__":
    main()
