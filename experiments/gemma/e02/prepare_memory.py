"""Build an E02 GPU payload from synthetic observations and archived shape metadata."""

import argparse
from pathlib import Path

from experiments.gemma.e01.prepare import G1, verify_metadata
from experiments.gemma.e02.build_matrix import assemble
from experiments.gemma.followup.prepare import MATRIX, longest_inputs
from experiments.gemma.validate import json_digest, read_json
from reelgpt.run import digest, write_json

PROTOCOL = Path("experiments/gemma/e02/memory-protocol.json")


def fixture(tokenizer, arm, length):
    description = "A walk through the invented fern garden."
    observations = {
        "caption": description,
        "speech_merge": {"segments": [{"start_s": float(f"{i}.1234"), "text": f"Listen {i}."} for i in range(16)]},
        # Five fractional digits on the first 73 overlays make the synthetic
        # timestamp delta match the archived 1,797-token overhead exactly.
        "ocr": {"items": [{"first_seen_s": float(f"{i}.{'12345' if i < 73 else '1234'}"),
                           "text": f"Amber{i}"} for i in range(170)]},
    }
    padding_words = 0
    for _ in range(8):
        observations["caption"] = description + " fern" * padding_words
        views, groups = assemble(observations, 190)
        ids = tokenizer.encode(views[arm], add_special_tokens=False)
        difference = length - 2 - len(ids)
        if difference == 0:
            if set(ids) & set(tokenizer.all_special_ids) or any(not groups[k] for k in groups):
                raise ValueError("Synthetic formatter yielded an invalid experience")
            return {
                "input_ids": [tokenizer.bos_token_id, *ids, tokenizer.eos_token_id],
                "padding_words_in_caption": padding_words,
                "retained_observations": {k: len(v) for k, v in groups.items()},
                "formatted_text_tokens": {k: len(tokenizer.encode(v, add_special_tokens=False))
                                          for k, v in views.items()},
            }
        padding_words += difference
        if padding_words < 0:
            break
    raise ValueError(f"Cannot construct a complete synthetic arm {arm} at length {length}")


def prepare(model_dir, payload):
    from transformers import AutoProcessor

    context = verify_metadata(model_dir)
    tokenizer = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False).tokenizer
    protocol = read_json(PROTOCOL)
    matrix = read_json(MATRIX)
    if matrix["run_authorized"] or matrix["training"]["model_context"] != context:
        raise ValueError("Unexpected E02 matrix or model context")
    shapes = longest_inputs(matrix)
    for arm, shape in shapes.items():
        rendered = fixture(tokenizer, arm, shape["sequence_tokens"])
        shape["synthetic_tokens_sha256"] = json_digest(rendered["input_ids"])
        shape["synthetic_formatting"] = {k: v for k, v in rendered.items() if k != "input_ids"}
    payload.mkdir(mode=0o700)
    write_json(payload / "manifest.json", {
        "experiment": protocol["experiment"], "protocol_sha256": digest(PROTOCOL),
        "foundation": read_json(G1)["foundation"], "g1_sha256": digest(G1),
        "matrix_sha256": digest(MATRIX), "model_context": context, "shapes": shapes,
        "archived_timestamp_delta": shapes["D"]["sequence_tokens"] - shapes["C"]["sequence_tokens"],
        "training_corpus_authorized": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("payload", type=Path)
    prepare(**vars(parser.parse_args()))
