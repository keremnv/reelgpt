"""Verify the historical AMI archive and make an immutable Gemma exposure order."""

import argparse
import math
import shutil
from pathlib import Path
from statistics import median

from experiments.ami.run import read_bundle
from experiments.gemma.validate import json_digest, read_json
from experiments.phase2.train_eval import build_phase2_training_example
from reelgpt.run import digest, write_json

G1 = Path("experiments/gemma/protocol.json")
E01 = Path("experiments/gemma/e01/protocol.json")
PROBES = Path("experiments/ami/probes.json")
SUBSET = Path("experiments/ami/reversal/subset.json")
HISTORICAL = Path("results/ami/input-manifest.json")
MODEL_HASHES = Path("infra/gemma/model.sha256")


def verify_metadata(model_dir):
    for line in MODEL_HASHES.read_text().splitlines():
        expected, name = line.split()
        if name != "model.safetensors" and digest(model_dir / name) != expected:
            raise ValueError(f"Official model metadata checksum differs: {name}")
    return int(read_json(model_dir / "config.json")["text_config"]["max_position_embeddings"])


def encode_window(text, tokenizer, cap, context):
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if not tokens or len(tokens) > cap or len(tokens) + 2 > context:
        raise ValueError(f"Empty or over-limit AMI window, target tokens {len(tokens)}, cap {cap}, context {context}")
    example = build_phase2_training_example(
        tokenizer, objective="raw", target_text=text, cue=None, system_message="", max_target_tokens=cap,
        raw_boundary_ids=(tokenizer.bos_token_id, tokenizer.eos_token_id),
    )
    if example["input_ids"] != [tokenizer.bos_token_id, *tokens, tokenizer.eos_token_id]:
        raise ValueError("The trainer changed the raw token sequence")
    return example


def token_index(rows, examples):
    total = 0
    index = []
    for row, ex in zip(rows, examples, strict=True):
        total += ex["supervised_tokens"]
        index.append({"id": row["experience_id"], "source_position": row.get("exposure_index"),
                      "source_text_sha256": json_digest(row["target_text"]),
                      "sequence_tokens": len(ex["input_ids"]), "supervised_tokens": ex["supervised_tokens"],
                      "cumulative_supervised_tokens": total, "tokens_sha256": json_digest(ex)})
    return index


def distribution(index, context):
    sizes = sorted(row["sequence_tokens"] for row in index)
    return {
        "windows": len(index), "supervised_tokens": index[-1]["cumulative_supervised_tokens"],
        "min": sizes[0], "median": median(sizes), "p95_nearest_rank": sizes[math.ceil(.95 * len(index)) - 1],
        "max": sizes[-1], "max_context_fraction": sizes[-1] / context,
        "longest": sorted(index, key=lambda row: (-row["sequence_tokens"], row["id"]))[:5],
        "truncated": 0, "padded": 0,
    }


def verify_order(rows):
    order = [(row["recorded_date"], row["phase"], row["start_s"]) for row in rows]
    if order != sorted(order) or len({row["experience_id"] for row in rows}) != len(rows):
        raise ValueError("AMI chronology or one-exposure membership differs")


def encode_bundle(tokenizer, schedule, heldout, manifest):
    cap, context = manifest["target_cap"], manifest["model_context"]
    verify_order(schedule)
    train = [encode_window(row["target_text"], tokenizer, cap, context) for row in schedule]
    held = [encode_window(row["target_text"], tokenizer, cap, context) for row in heldout]
    return train, held


def validate_inputs(payload, tokenizer):
    manifest = read_json(payload / "manifest.json")
    files = {"schedule.json", "heldout.json"}
    if manifest["protocol"] != read_json(E01) or set(manifest["original_files"]) != files:
        raise ValueError("Unapproved E01 protocol")
    if {path.name for path in payload.iterdir()} != {"manifest.json", *files}:
        raise ValueError("Unexpected E01 payload files")
    expected_locks = {str(path): digest(path) for path in (G1, E01, SUBSET, PROBES, MODEL_HASHES)}
    if manifest["protocol_files"] != expected_locks:
        raise ValueError("E01 probe, base or protocol checksum differs")
    if any(digest(payload / name) != manifest["original_files"][name] for name in files):
        raise ValueError("Historical AMI file checksum differs")
    schedule, heldout = (read_json(payload / name) for name in ("schedule.json", "heldout.json"))
    if [row["exposure_index"] for row in schedule] != list(range(1, len(schedule) + 1)):
        raise ValueError("AMI exposure cursor mismatch")
    if manifest["protocol"]["checkpoints"][-1] != len(schedule):
        raise ValueError("Final checkpoint differs from schedule")
    train, held = encode_bundle(tokenizer, schedule, heldout, manifest)
    training_index, heldout_index = token_index(schedule, train), token_index(heldout, held)
    if (training_index != manifest["training_order"] or heldout_index != manifest["heldout_order"]
            or json_digest(train) != manifest["training_tokens_sha256"]
            or json_digest(held) != manifest["heldout_tokens_sha256"]):
        raise ValueError("Retokenised rows do not match the frozen E01 manifest")
    return manifest, schedule, heldout, train, held


def prepare(original, model_dir, output, published):
    from transformers import AutoProcessor

    history, schedule, heldout = read_bundle(original)
    if history != read_json(HISTORICAL):
        raise ValueError("Original permission and schedule manifest differs from repository")
    g1 = read_json(G1)
    tokenizer = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False).tokenizer
    context = verify_metadata(model_dir)
    protocol = read_json(E01)
    manifest = {
        "protocol": protocol, "foundation": g1["foundation"],
        "original_manifest_sha256": digest(HISTORICAL), "original_files": history["files"],
        "archive_sha256": history["archive_sha256"], "source": history["archive"],
        "source_licence": history["source_licence"], "attribution": history["attribution"],
        "scope": history["scope"], "source_transform": history["transform"],
        "target_cap": g1["training"]["max_target_tokens"], "model_context": context,
        "bos": tokenizer.bos_token_id, "eos": tokenizer.eos_token_id,
        "protocol_files": {str(path): digest(path) for path in (G1, E01, SUBSET, PROBES, MODEL_HASHES)},
        "run_ids": [f"gemma-e01-ami-chronological-s{seed}" for seed in protocol["seeds"]],
    }
    train, held = encode_bundle(tokenizer, schedule, heldout, manifest)
    manifest.update({
        "training_order": token_index(schedule, train), "heldout_order": token_index(heldout, held),
        "training_tokens_sha256": json_digest(train), "heldout_tokens_sha256": json_digest(held),
    })
    manifest["audit"] = {part: distribution(manifest[f"{part}_order"], context) for part in ("training", "heldout")}
    output.mkdir(mode=0o700, parents=True)
    for name in history["files"]:
        shutil.copyfile(original / name, output / name)
        (output / name).chmod(0o600)
    write_json(output / "manifest.json", manifest)
    validate_inputs(output, tokenizer)
    published.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(output / "manifest.json", published)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "model_dir", "output", "published"):
        parser.add_argument(name, type=Path)
    prepare(**vars(parser.parse_args()))
