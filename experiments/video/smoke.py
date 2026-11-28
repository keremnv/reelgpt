"""Probe the released Qwen3-VL candidate with generated video frames."""

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.video_utils import VideoMetadata

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
PROMPT = "What color is the moving square? Answer briefly."


def prepare(processor, count, frame_dir, *, prompt=PROMPT):
    content = [{"type": "text", "text": prompt}]
    inputs = {}
    timestamps = []
    if count:
        manifest = json.loads((frame_dir / "frames.json").read_text())
        available = manifest["frames"]
        if len(available) < count:
            raise ValueError("Frame manifest provides fewer frames than requested")
        indices = np.linspace(0, len(available) - 1, count, dtype=int)
        timestamps = [available[index]["seconds"] for index in indices]
        images = []
        for index in indices:
            with Image.open(frame_dir / available[index]["file"]) as image:
                images.append(np.asarray(image.convert("RGB")))
        content.insert(0, {"type": "video"})
        # Use integer millisecond ticks so the processor can recover the actual PTS.
        metadata = VideoMetadata(
            total_num_frames=count, fps=1000,
            frames_indices=[round(seconds * 1000) for seconds in timestamps],
        )
        inputs = {
            "videos": [np.stack(images)],
            "videos_kwargs": {
                "video_metadata": [metadata], "do_sample_frames": False,
                "size": {"shortest_edge": 1024, "longest_edge": 524288},
            },
        }
    message = [{"role": "user", "content": content}]
    prompt = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
    return processor(text=[prompt], return_tensors="pt", **inputs), timestamps


def update(model, inputs):
    torch.manual_seed(42)
    last_layer = model.config.text_config.num_hidden_layers - 1
    target = f"language_model.layers.{last_layer}.self_attn.q_proj"
    adapter = get_peft_model(model, LoraConfig(
        r=2, lora_alpha=4, target_modules=[target],
    ))
    trainable = [param for param in adapter.parameters() if param.requires_grad]
    if not trainable or any(param.requires_grad for param in model.visual.parameters()):
        raise RuntimeError("Expected language adapters with frozen vision weights")
    optimizer = torch.optim.AdamW(trainable, lr=0.005)
    labels = torch.full_like(inputs["input_ids"], -100)
    labels[:, -1] = inputs["input_ids"][:, -1]
    started = time.monotonic()
    adapter.train()
    loss = adapter(**inputs, labels=labels, use_cache=False).loss
    loss.backward()
    optimizer.step()
    weights = [p for name, p in adapter.named_parameters() if ".lora_B." in name]
    updates = sum(torch.count_nonzero(p).item() for p in weights)
    if not updates:
        raise RuntimeError("Language adapter weights did not change")
    return {
        "loss": loss.item(), "seconds": time.monotonic() - started,
        "trainable_parameters": sum(p.numel() for p in trainable),
        "target_module": target, "nonzero_lora_b": updates, "vision_parameters_frozen": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-dir", type=Path)
    parser.add_argument("--frames", type=int, choices=(0, 2, 4, 8), default=0)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--update", action="store_true")
    args = parser.parse_args()
    if args.frames and args.frame_dir is None:
        parser.error("--frame-dir is required for video")
    if args.update and (not args.frames or args.prepare_only):
        parser.error("--update needs a model run with video")

    started = time.monotonic()
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    inputs, timestamps = prepare(processor, args.frames, args.frame_dir, prompt=args.prompt)
    report = {
        "source": "model-generated observation" if not args.prepare_only else "processor output",
        "model": {"id": MODEL, "revision": REVISION},
        "prompt": args.prompt,
        "frame_seconds": timestamps,
        "frame_manifest_sha256": (
            hashlib.file_digest((args.frame_dir / "frames.json").open("rb"), "sha256").hexdigest()
            if args.frames else None
        ),
        "input_shapes": {name: list(value.shape) for name, value in inputs.items()},
        "visual_token_count": (inputs["input_ids"] == processor.video_token_id).sum().item(),
        "processor_seconds": time.monotonic() - started,
    }
    if not args.prepare_only:
        started = time.monotonic()
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL, revision=REVISION, local_files_only=True,
            dtype=getattr(torch, args.dtype), use_safetensors=True, low_cpu_mem_usage=True,
        ).eval()
        report["load_seconds"] = time.monotonic() - started
        started = time.monotonic()
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=12, do_sample=False)
        report["inference_seconds"] = time.monotonic() - started
        report["reply"] = processor.decode(output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        if args.update:
            report["adapter_update"] = update(model, inputs)
    report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
