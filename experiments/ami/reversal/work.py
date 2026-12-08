"""Train the reversed lineage or evaluate saved AMI adapters in a fresh process."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from peft import PeftModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from experiments.ami.reversal.prepare import SUBSET, TOKENS_PER_SEED, cumulative, verify_reversal
from experiments.ami.run import (
    BACKBONE, CHECKPOINTS, PROBES, SEEDS, evaluate_transcripts, read_bundle, run_arm, transcript_cohorts,
)
from experiments.longitudinal.train_eval import resolve_eos_ids
from experiments.phase2.train_eval import BACKBONES, evaluate_phase2, generate_batch_phase2
from reelgpt.run import digest, write_json


def verify_payload(payload):
    meta = json.loads((payload / "manifest.json").read_text())
    actual = {str(path.relative_to(payload)): digest(path) for path in payload.rglob("*")
              if path.is_file() and path != payload / "manifest.json"}
    if actual != meta["files"]:
        raise ValueError("Outer bundle checksum mismatch")
    proof = meta["proof"]
    if (proof["probes_sha256"] != digest(PROBES) or proof["subset_sha256"] != digest(SUBSET)
            or proof["reversed_schedule_sha256"] != actual["reversed/schedule.json"]):
        raise ValueError("Protocol checksum mismatch")
    _, schedule, heldout = read_bundle(payload / "reversed")
    positions = {row["id"]: row["original_exposure"] for row in proof["order"]}
    original = [dict(row, exposure_index=positions[row["experience_id"]])
                for row in sorted(schedule, key=lambda row: positions[row["experience_id"]])]
    verify_reversal(original, schedule)
    original_bytes = (json.dumps(original, indent=2, allow_nan=False) + "\n").encode()
    if hashlib.sha256(original_bytes).hexdigest() != proof["original_schedule_sha256"]:
        raise ValueError("Reconstructed input does not match the original schedule digest")
    if cumulative(schedule)[-1] != TOKENS_PER_SEED:
        raise ValueError("Unexpected supervised token budget")
    return proof, schedule, heldout, positions


def verify_optimizer(path, exposure):
    state = torch.load(path, map_location="cpu", weights_only=True)["state"]
    if len(state) != 16 or {int(value["step"].item()) for value in state.values()} != {exposure}:
        raise ValueError(f"Invalid persistent AdamW state at exposure {exposure}")
    return {"sha256": digest(path), "slots": len(state), "step": exposure}


def load_base():
    cfg = BACKBONES[BACKBONE]
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"], revision=cfg["revision"], dtype=torch.bfloat16,
        use_safetensors=True, attn_implementation="sdpa", local_files_only=True,
    ).to("cuda").eval()
    model.requires_grad_(False)
    return model, tokenizer


def paired_decode(model, tokenizer, eval_spec):
    subset = json.loads(SUBSET.read_text())
    cases = {r["id"]: (group, r["prompt"]) for group, rows in eval_spec["prompts"].items() for r in rows}
    device = next(model.parameters()).device
    eos_cfg = model.generation_config.eos_token_id
    eos_ids = resolve_eos_ids(model, tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    prompts = [cases[key][1] for key in subset["prompt_ids"]]
    rows = {}
    for limit in subset["limits"]:
        started = time.monotonic()
        cfg = GenerationConfig(max_new_tokens=limit, do_sample=False, eos_token_id=eos_cfg, pad_token_id=pad_id)
        generated = generate_batch_phase2(
            model, tokenizer, prompts, system_message=eval_spec["system_message"], is_chat_model=True,
            generation_config=cfg, eos_ids=eos_ids, device=device, batch_size=24, preserve_raw=True,
        )
        torch.cuda.synchronize()
        rows[str(limit)] = {"seconds": time.monotonic() - started, "rows": [
            {"id": key, "group": cases[key][0], "prompt": cases[key][1], **out,
             "actual_generated_tokens": out["reply_tokens"] + int(out["eos_terminated"]),
             "truncated": not out["eos_terminated"] and out["reply_tokens"] == limit}
            for key, out in zip(subset["prompt_ids"], generated, strict=True)
        ]}
    return rows


def decode(payload, output, seed, proof, schedule, heldout, positions):
    base, tokenizer = load_base()
    eval_spec = json.loads(PROBES.read_text())
    destination = output / "paired"
    destination.mkdir(exist_ok=True)
    if seed is None:
        write_json(destination / "base.json", {"order": "base", "exposure": 0, "limits": paired_decode(base, tokenizer, eval_spec)})
        return
    arm = f"seed-{seed}"
    for order, path in (("original", payload / "reference" / arm), ("reversed", output / arm)):
        for exposure in CHECKPOINTS:
            snapshot = path / f"snapshot-{exposure}"
            model = PeftModel.from_pretrained(base, snapshot, local_files_only=True).eval()
            opt = verify_optimizer(snapshot / "optimizer.pt", exposure) if order == "reversed" else None
            write_json(destination / f"{order}-{arm}-{exposure}.json", {
                "order": order, "seed": seed, "exposure": exposure, "optimizer": opt,
                "adapter_sha256": digest(snapshot / "adapter_model.safetensors"),
                "limits": paired_decode(model, tokenizer, eval_spec),
            })
            base = model.unload()
            del model
            print(f"Paired decode complete: {order} seed {seed} exposure {exposure}", flush=True)
    cohorts = transcript_cohorts(schedule, heldout, positions)
    for exposure in sorted({row["reversed_matched_exposure"] for row in proof["pairs"]} - set(CHECKPOINTS)):
        snapshot = output / arm / f"snapshot-{exposure}"
        model = PeftModel.from_pretrained(base, snapshot, local_files_only=True).eval()
        optimizer = verify_optimizer(snapshot / "optimizer.pt", exposure)
        ev = evaluate_phase2(model, tokenizer, eval_spec, is_chat_model=True, device=torch.device("cuda"), batch_size=24)
        ev["supplemental"] = evaluate_transcripts(model, tokenizer, exposure, cohorts)
        write_json(destination / f"matched-{arm}-{exposure}.json", {
            "seed": seed, "exposure": exposure, "optimizer": optimizer,
            "adapter_sha256": digest(snapshot / "adapter_model.safetensors"), **ev,
        })
        base = model.unload()
        del model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "decode"))
    parser.add_argument("payload", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("seed", choices=("base", *(str(seed) for seed in SEEDS)))
    args = parser.parse_args()
    proof, schedule, heldout, positions = verify_payload(args.payload)
    if args.mode == "train":
        if args.seed == "base":
            raise ValueError("The unchanged base has no training arm")
        run_arm(args.payload / "reversed", args.output, f"seed-{args.seed}",
                baseline_dir=args.payload / "reference/base", original_positions=positions,
                extra_snapshots=[row["reversed_matched_exposure"] for row in proof["pairs"]])
    else:
        decode(args.payload, args.output, None if args.seed == "base" else int(args.seed),
               proof, schedule, heldout, positions)


if __name__ == "__main__":
    main()
