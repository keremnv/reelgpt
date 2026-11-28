"""Run fresh chats against the pinned v0.1 text baseline on CPU."""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from reelgpt.run import digest

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
SYSTEM_MESSAGE = "Respond to the user's message."


@torch.inference_mode()
def reply(model, tokenizer, generation, message, *, device=None, system_message=SYSTEM_MESSAGE):
    inputs = tokenizer.apply_chat_template(
        [{"role": "system", "content": system_message}, {"role": "user", "content": message}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    if device is not None:
        inputs = inputs.to(device)
    output = model.generate(**inputs, generation_config=generation)
    continuation = output[0, inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(continuation, skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    input_source = parser.add_mutually_exclusive_group(required=True)
    input_source.add_argument("message", nargs="?", help="User message for a fresh chat")
    input_source.add_argument("--probes", type=Path, help="JSON file with an array of user messages")
    parser.add_argument("--adapter", type=Path, help="Local PEFT adapter directory with safetensors weights")
    args = parser.parse_args()

    try:
        probes = json.loads(args.probes.read_text()) if args.probes else [args.message]
    except (OSError, ValueError) as error:
        parser.error(f"could not read probes: {error}")
    if not isinstance(probes, list) or not probes or any(
        not isinstance(probe, str) or not probe.strip() for probe in probes
    ):
        parser.error("provide a non-empty set of non-blank user messages")

    adapter_files = None
    if args.adapter is not None:
        adapter_files = [args.adapter / name for name in ("adapter_config.json", "adapter_model.safetensors")]
        if not all(path.is_file() for path in adapter_files):
            parser.error("the adapter directory must contain adapter_config.json and adapter_model.safetensors")
        config = json.loads(adapter_files[0].read_text())
        if config.get("base_model_name_or_path") != MODEL_ID or config.get("revision") not in (REVISION, None):
            parser.error(f"adapter must target {MODEL_ID} at the pinned revision")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, use_safetensors=True,
    )
    decoding = {
        "max_new_tokens": 64,
        "do_sample": False,
        "eos_token_id": model.generation_config.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
    }
    generation = GenerationConfig(**decoding)
    if args.adapter is not None:
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
    model.eval()

    if args.probes:
        print(json.dumps({
            "base": {"id": MODEL_ID, "revision": REVISION},
            "system_message": SYSTEM_MESSAGE,
            "generation": decoding,
            "adapter_sha256": {path.name: digest(path) for path in adapter_files} if adapter_files else None,
            "replies": [
                {"message": probe, "reply": reply(model, tokenizer, generation, probe)}
                for probe in probes
            ],
        }, ensure_ascii=False, indent=2))
    else:
        print(reply(model, tokenizer, generation, args.message))


if __name__ == "__main__":
    main()
