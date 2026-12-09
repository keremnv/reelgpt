"""Prepare evaluation adapters and non-corpus shape fixtures for the L4 worker."""

import argparse
from pathlib import Path
import shutil

from experiments.gemma.e01.prepare import G1, PROBES, SUBSET
from experiments.gemma.validate import read_json
from reelgpt.run import digest, write_json

PROTOCOL = Path("experiments/gemma/followup/protocol.json")
BASELINE = Path("results/gemma/e01/run-metrics.json")
INPUTS = Path("results/gemma/e01/input-manifest.json")
MATRIX = Path("results/gemma/e02/matrix.json")
WORKER_NAMES = ("adapter_config.json", "adapter_model.safetensors", "manifest.json")


def longest_inputs(matrix):
    return {arm: {
        "sequence_tokens": max(row["arms"][arm]["sequence_tokens"] for row in matrix["ordered_experiences"]),
        "longest_ids": [r["id"] for r in matrix["ordered_experiences"]
                        if r["arms"][arm]["sequence_tokens"] == matrix["arms"][arm]["max_sequence_tokens"]],
        "supervised_tokens_per_seed": matrix["arms"][arm]["supervised_tokens"],
    } for arm in matrix["arms"]}


def prepare(previous, destination):
    spec, baseline, matrix = (read_json(path) for path in (PROTOCOL, BASELINE, MATRIX))
    expected = read_json(INPUTS)
    if baseline["manifest_sha256"] != digest(INPUTS):
        raise ValueError("Historical E01 token lock differs")
    if expected["protocol_files"][str(PROBES)] != digest(PROBES) or expected["protocol_files"][str(SUBSET)] != digest(SUBSET):
        raise ValueError("Historical E01 prompt or subset digest differs")
    if matrix["run_authorized"] or len(matrix["ordered_experiences"]) != 63:
        raise ValueError("Unexpected E02 archived protocol")
    destination.mkdir(mode=0o700, parents=True)
    models = {}
    for name in spec["decode"]["models"]:
        if name == "base":
            continue
        seed = name.removeprefix("seed-")
        source = previous / name / "step-320"
        files = baseline["seeds"][seed]["checkpoint_files"]["320"]
        if any(digest(source / f) != checksum for f, checksum in files.items()):
            raise ValueError(f"E01 checkpoint digest differs for {name}")
        if read_json(source / "manifest.json")["next_ordinal"] != 320:
            raise ValueError(f"Invalid E01 ordinal for {name}")
        folder = destination / name
        folder.mkdir()
        for f in WORKER_NAMES:
            shutil.copyfile(source / f, folder / f)
        models[name] = {f: files[f] for f in WORKER_NAMES}
    write_json(destination / "manifest.json", {
        "experiment": spec["experiment"],
        "foundation": read_json(G1)["foundation"],
        "protocol_sha256": digest(PROTOCOL),
        "probes_sha256": digest(PROBES),
        "subset_sha256": digest(SUBSET),
        "original_e01_input_sha256": digest(INPUTS),
        "original_e02_matrix_sha256": digest(MATRIX),
        "models": models,
        "shapes": longest_inputs(matrix),
        "context_limit": matrix["training"]["model_context"],
        "scope": "E01 frozen evaluation and one synthetic forward/backward/AdamW update per E02 shape",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("destination", type=Path)
    prepare(**vars(parser.parse_args()))
