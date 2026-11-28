"""Check candidate processor and model-class compatibility without downloading weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from PIL import Image
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

CANDIDATES = {
    "smol": ("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "4cde9d208e19519c36917aa170fffc7e381aa0ad"),
    "gemma3n": ("google/gemma-3n-E2B-it", "5e092ebca197cdcd8d8b195040accf22693501bc"),
    "gemma4": ("google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=CANDIDATES)
    parser.add_argument("frames", type=Path)
    args = parser.parse_args()
    model_id, revision = CANDIDATES[args.candidate]
    config = AutoConfig.from_pretrained(model_id, revision=revision)
    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    with torch.device("meta"):
        skeleton = AutoModelForImageTextToText.from_config(config)
    images = []
    paths = sorted(args.frames.glob("frame-*.png"))
    for path in (paths[0], paths[-1]):
        with Image.open(path) as image:
            images.append(np.array(image.convert("RGB")))
    video = np.stack(images)
    content = [
        {"type": "video"},
        {"type": "text", "text": "What moves in the clip?"},
    ]
    kwargs = {"videos": [[video]] if args.candidate == "smol" else [video], "do_sample_frames": False}
    if args.candidate == "gemma4":
        content.append({"type": "audio"})
        seconds = np.arange(16000, dtype=np.float32) / 16000
        signal = np.sin(2 * np.pi * 500 * seconds) * np.exp(-3 * seconds)
        kwargs.update(audio=[signal], sampling_rate=16000)
    template = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
    )
    inputs = processor(text=template, return_tensors="pt", **kwargs)
    print(json.dumps({
        "model": model_id, "revision": revision, "transformers": transformers.__version__,
        "processor": type(processor).__name__, "model_class": type(skeleton).__name__,
        "parameter_count": sum(param.numel() for param in skeleton.parameters()),
        "tensors": {key: list(value.shape) for key, value in inputs.items()},
        "model_weights_loaded": False,
    }, indent=2))


if __name__ == "__main__":
    main()
