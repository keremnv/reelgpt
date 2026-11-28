"""Write context-conditioned teacher answers for a context-free student smoke."""

import argparse
import json
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from reelgpt.chat import MODEL_ID, REVISION, SYSTEM_MESSAGE, reply
from reelgpt.run import digest, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("context", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path, help="Fresh directory for dataset and provenance")
    args = parser.parse_args()
    context = args.context.read_text()
    prompts = json.loads(args.prompts.read_text())
    args.output.mkdir(parents=True)
    teacher_system = SYSTEM_MESSAGE + "\n\nReference material:\n" + context
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, use_safetensors=True,
    ).eval()
    decoding = {
        "max_new_tokens": 24, "do_sample": False,
        "eos_token_id": model.generation_config.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
    }
    generation = GenerationConfig(**decoding)
    rows = [
        {"prompt": prompt, "answer": reply(model, tokenizer, generation, prompt, system_message=teacher_system)}
        for prompt in prompts
    ]
    if not rows or any(not row["answer"] for row in rows):
        raise ValueError("The teacher produced an empty dataset or answer")
    write_json(args.output / "dataset.json", rows)
    write_json(args.output / "teacher.json", {
        "base": {"id": MODEL_ID, "revision": REVISION},
        "context_sha256": digest(args.context), "prompts_sha256": digest(args.prompts),
        "decoding": decoding, "dataset_sha256": digest(args.output / "dataset.json"),
    })


if __name__ == "__main__":
    main()
