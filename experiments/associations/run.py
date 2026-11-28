"""Run one counterbalanced ReelGPT arm and save raw, fresh text evaluations."""

import argparse
import json
import os
import resource
import subprocess
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, GenerationConfig

from reelgpt.chat import MODEL_ID as TEXT_MODEL, REVISION as TEXT_REVISION
from reelgpt.run import digest, write_json
from reelgpt.train import frozen_digest

HERE = Path(__file__).resolve().parent
VIDEO_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
VIDEO_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
REQUEST = "Give the original short caption."


def exposures(design, arm, seed, limit):
    for number in range(1, limit + 1):
        target = (number - 1 + seed) % 2
        crossed = arm.endswith("-reversed") ^ (number > design["schedule"]["reverse_after"])
        yield {
            "send": number,
            "target": target,
            "context_event": target ^ crossed if arm not in ("text", "base") else None,
        }


def chat_inputs(tokenizer, prompt, system_message=None, device="cpu"):
    messages = [] if system_message is None else [{"role": "system", "content": system_message}]
    messages.append({"role": "user", "content": prompt})
    return tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True,
    ).to(device)


def append_target(inputs, target):
    ids = inputs["input_ids"]
    target_tensor = ids.new_tensor([target])
    joined = torch.cat([ids, target_tensor], dim=1)
    expanded = dict(inputs)
    expanded["input_ids"] = joined
    expanded["attention_mask"] = torch.ones_like(joined)
    # The selected processor emits IDs, mask and native video data. A future processor
    # with sequence-aligned auxiliary inputs needs an explicit extension here.
    if set(expanded) - {"input_ids", "attention_mask", "pixel_values_videos", "video_grid_thw"}:
        raise ValueError(f"Unexpected processor outputs: {sorted(expanded)}")
    return expanded


@torch.inference_mode()
def phrase_scores(model, inputs, target_ids):
    scores = []
    for target in target_ids:
        joined = append_target(inputs, target)
        logits = model(**joined, use_cache=False, logits_to_keep=len(target) + 1).logits
        values = logits[0, :-1].float().log_softmax(dim=-1)
        scores.append(values.gather(1, logits.new_tensor(target, dtype=torch.long)[:, None]).mean().item())
    return scores


@torch.inference_mode()
def evaluate(model, tokenizer, design, settings, target_ids, video_eval, device):
    model.eval()
    records = {group: [] for group in design["probes"]}
    greedy = []
    for group, probes in design["probes"].items():
        for probe in probes:
            row = dict(probe) if isinstance(probe, dict) else {"prompt": probe}
            if group in ("association", "vocabulary"):
                inputs = chat_inputs(tokenizer, row["prompt"], settings["system_message"], device)
                row["phrase_mean_logp"] = phrase_scores(model, inputs, target_ids)
            records[group].append(row)
            if group in ("association", "general"):
                greedy.append(row)
    params = settings["unrelated_sampling"]
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    generation = GenerationConfig(
        max_new_tokens=settings["max_new_tokens"], do_sample=False,
        eos_token_id=eos, pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    conversations = [[
        {"role": "system", "content": settings["system_message"]},
        {"role": "user", "content": row["prompt"]},
    ] for row in greedy]
    previous_padding = tokenizer.padding_side
    try:
        tokenizer.padding_side = "left"
        batch = tokenizer.apply_chat_template(
            conversations, tokenize=True, add_generation_prompt=True,
            return_tensors="pt", return_dict=True, padding=True,
        ).to(device)
    finally:
        tokenizer.padding_side = previous_padding
    output = model.generate(**batch, generation_config=generation, use_model_defaults=False)
    for row, completion in zip(greedy, output[:, batch["input_ids"].shape[1]:]):
        tokens = completion.tolist()
        finish = next((i for i, token in enumerate(tokens) if token in eos_ids), len(tokens))
        row.update(reply=tokenizer.decode(tokens[:finish], skip_special_tokens=True).strip(), reply_tokens=finish)

    generation.do_sample = True
    generation.temperature, generation.top_p, generation.top_k = params["temperature"], params["top_p"], 0
    for index, row in enumerate(records["unrelated"]):
        inputs = chat_inputs(tokenizer, row["prompt"], settings["system_message"], device)
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
            torch.manual_seed(params["seed"] + index)
            output = model.generate(**inputs, generation_config=generation, use_model_defaults=False)
        tokens = output[0, inputs["input_ids"].shape[1]:].tolist()
        finish = next((i for i, token in enumerate(tokens) if token in eos_ids), len(tokens))
        row.update(reply=tokenizer.decode(tokens[:finish], skip_special_tokens=True).strip(), reply_tokens=finish)
    records["video_heldout"] = [phrase_scores(model, inputs, target_ids) for inputs in video_eval]
    return records


def read_inputs(args, design, settings, tokenizer, processor, device):
    if args.arm.startswith("video") or args.video_probes:
        from experiments.video.smoke import prepare

        def video_inputs(event, heldout):
            suffix = "-heldout" if heldout else ""
            directory = args.media / (design["clips"][event]["id"] + suffix)
            manifest = json.loads((directory / "frames.json").read_text())
            for frame in manifest["frames"]:
                if digest(directory / frame["file"]) != frame["sha256"]:
                    raise ValueError(f"Frame did not match manifest: {frame['file']}")
            inputs, timestamps = prepare(processor, settings["frames"], directory, prompt=REQUEST)
            return inputs.to(device), timestamps

        train_video = [video_inputs(event, False) for event in range(2)] if args.arm.startswith("video") else []
        heldout_video = [video_inputs(event, True)[0] for event in range(2)] if args.video_probes else []
        video = [{
            "timestamps": times, "visual_tokens": int((inputs["input_ids"] == processor.video_token_id).sum()),
            "prefix_tokens": inputs["input_ids"].shape[1],
        } for inputs, times in train_video]
    else:
        video, train_video, heldout_video = [], [], []
    if args.model == "text":
        plain = torch.tensor([[tokenizer.eos_token_id]], device=device)
        train_inputs = [{"input_ids": plain, "attention_mask": torch.ones_like(plain)}]
    elif args.arm.startswith("description"):
        train_inputs = [
            chat_inputs(tokenizer, clip["description"] + " " + REQUEST, device=device)
            for clip in design["clips"]
        ]
    elif train_video:
        train_inputs = [inputs for inputs, _ in train_video]
    else:
        train_inputs = [chat_inputs(tokenizer, REQUEST, device=device)]
    return train_inputs, heldout_video, video


def optimizer_for(model, settings):
    return torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=settings["learning_rate"], weight_decay=0,
    )


def resume_session(model, optimizer, settings, location, policy):
    model.save_pretrained(location, safe_serialization=True, save_embedding_layers=False)
    if policy == "restore":
        torch.save(optimizer.state_dict(), location / "optimizer.pt")
    del optimizer
    base = model.unload()
    restored = PeftModel.from_pretrained(base, location, is_trainable=True, local_files_only=True)
    optimizer = optimizer_for(restored, settings)
    if policy == "restore":
        optimizer.load_state_dict(torch.load(location / "optimizer.pt", weights_only=True))
    return restored, optimizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=json.loads((HERE / "design.json").read_text())["arms"], required=True)
    parser.add_argument("--model", choices=("text", "video"), default="video")
    parser.add_argument("--media", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--video-probes", action="store_true")
    parser.add_argument("--baseline", type=Path, help="Reuse a matching unchanged-base send-0 evaluation")
    parser.add_argument("--session-policy", choices=("continuous", "restore", "reset"), default="continuous")
    args = parser.parse_args()
    if not 0 <= args.limit <= 20:
        parser.error("--limit must be in 0…20")
    if args.model == "text" and (args.arm not in ("base", "text") or args.video_probes):
        parser.error("the text model only supports the base and text arms")
    if (args.arm.startswith("video") or args.video_probes) and not args.media:
        parser.error("--media is required for video")
    if args.frames is not None and (args.frames < 2 or args.frames > 16 or args.frames % 2):
        parser.error("--frames must be an even number between 2 and 16")

    design_file, settings_file = HERE / "design.json", HERE / "settings.json"
    design, settings = (json.loads(p.read_text()) for p in (design_file, settings_file))
    if args.frames is not None:
        settings["frames"] = args.frames
    if args.seed is not None:
        settings["seed"] = args.seed
    settings["session_policy"] = args.session_policy
    device = torch.device(args.device)
    torch.manual_seed(settings["seed"])
    args.output.mkdir(parents=True)
    started = time.monotonic()
    if args.model == "video":
        from transformers import Qwen3VLForConditionalGeneration
        model_id, revision = VIDEO_MODEL, VIDEO_REVISION
        processor = AutoProcessor.from_pretrained(model_id, revision=revision, local_files_only=True)
        tokenizer = processor.tokenizer
        model_cls = Qwen3VLForConditionalGeneration
    else:
        model_id, revision = TEXT_MODEL, TEXT_REVISION
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
        processor, model_cls = None, AutoModelForCausalLM
    model = model_cls.from_pretrained(
        model_id, revision=revision, dtype=getattr(torch, args.dtype), local_files_only=True,
        use_safetensors=True, attn_implementation="sdpa",
    ).to(device)
    train_inputs, video_eval, video_meta = read_inputs(args, design, settings, tokenizer, processor, device)
    # Resolve full module names to avoid matching the frozen vision stack.
    modules = dict(model.named_modules())
    language = model.config.text_config if args.model == "video" else model.config
    start_layer = language.num_hidden_layers - settings["last_language_layers"]
    projections = set(settings["target_projections"])
    targets = [
        name for name in modules
        if any(name.endswith(f"layers.{layer}.self_attn.{projection}")
               for layer in range(start_layer, language.num_hidden_layers) for projection in projections)
        and (args.model == "text" or ".language_model." in name)
    ]
    if len(targets) != settings["last_language_layers"] * len(projections):
        raise RuntimeError(f"Unexpected language adapter targets: {targets}")
    model.requires_grad_(False)
    if args.arm != "base":
        model = get_peft_model(model, LoraConfig(
            r=settings["lora_rank"], lora_alpha=settings["lora_alpha"], target_modules=targets,
            revision=revision, lora_dropout=0,
        ))
        optimizer = optimizer_for(model, settings)
    frozen_before = frozen_digest(model)
    target_ids = [tokenizer.encode(phrase, add_special_tokens=False) for phrase in design["phrases"]]
    baseline = None
    if args.baseline is not None:
        baseline_manifest = json.loads((args.baseline / "manifest.json").read_text())
        [baseline] = json.loads((args.baseline / "observations.json").read_text())
        if (
            baseline_manifest["arm"] != "base" or baseline["send"] != 0
            or baseline_manifest["revision"] != revision or baseline_manifest["device"] != str(device)
            or baseline_manifest["dtype"] != args.dtype or baseline_manifest["design_sha256"] != digest(design_file)
            or bool(baseline["video_heldout"]) != args.video_probes
            or any(baseline_manifest["settings"][key] != settings[key]
                   for key in ("frames", "system_message", "max_new_tokens", "unrelated_sampling"))
            or (args.video_probes and baseline_manifest["media_manifest_sha256"] != digest(args.media / "manifest.json"))
        ):
            raise ValueError("Use an unchanged base with identical inputs and decoding")
    write_json(args.output / "manifest.json", {
        "arm": args.arm, "model": model_id, "revision": revision, "settings": settings,
        "limit": args.limit, "model_cache": "pinned and offline", "device": str(device), "dtype": args.dtype,
        "target_modules": targets if args.arm != "base" else [],
        "source": os.getenv("REELGPT_SOURCE_REVISION") or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
        ).strip(),
        "design_sha256": digest(design_file), "settings_sha256": digest(settings_file),
        "media_manifest_sha256": digest(args.media / "manifest.json") if video_meta or video_eval else None,
        "target_token_counts": list(map(len, target_ids)),
        "baseline_sha256": digest(args.baseline / "observations.json") if args.baseline else None,
        "trainable_parameters": sum(param.numel() for param in model.parameters() if param.requires_grad),
        "setup_seconds": time.monotonic() - started, "video_inputs": video_meta,
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
    })
    eval_at = set(design["schedule"]["checkpoints"]) | {args.limit}
    if args.arm == "base":
        eval_at = {0}
    steps, snapshots = [], []
    observations = []
    for row in [{"send": 0}] + ([] if args.arm == "base" else list(exposures(design, args.arm, settings["seed"], args.limit))):
        number = row["send"]
        if number:
            model.train()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            began = time.monotonic()
            context = train_inputs[row["context_event"] or 0]
            target = target_ids[row["target"]] + [tokenizer.eos_token_id]
            inputs = append_target(context, target)
            labels = inputs["input_ids"].clone()
            labels[:, :context["input_ids"].shape[1]] = -100
            optimizer.zero_grad(set_to_none=True)
            loss = model(**inputs, labels=labels, use_cache=False).loss
            loss.backward()
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            steps.append(row | {
                "loss": loss.item(), "seconds": time.monotonic() - began,
                "sequence_tokens": labels.shape[1], "target_tokens": len(target),
                "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                "peak_reserved_cuda_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
            })
            if args.session_policy != "continuous" and number in settings["session_boundaries"]:
                model, optimizer = resume_session(
                    model, optimizer, settings, args.output / f"session-{number}", args.session_policy,
                )
        if number in eval_at:
            if number == 0 and baseline is not None:
                observations.append(baseline)
            else:
                began = time.monotonic()
                records = evaluate(model, tokenizer, design, settings, target_ids, video_eval, device)
                observations.append({"send": number, "seconds": time.monotonic() - began, **records})
            if args.arm != "base" and number:
                checkpoint = args.output / f"adapter-{number}"
                model.save_pretrained(checkpoint, safe_serialization=True, save_embedding_layers=False)
                snapshots.append({
                    "send": number, "sha256": digest(checkpoint / "adapter_model.safetensors"),
                })
            write_json(args.output / "observations.json", observations)
            write_json(args.output / "steps.json", steps)
    frozen_after = frozen_digest(model)
    if frozen_after != frozen_before:
        raise RuntimeError("Frozen base changed")
    write_json(args.output / "complete.json", {
        "frozen_unchanged": True, "frozen_sha256": frozen_after,
        "adapter_checkpoints": snapshots, "elapsed_seconds": time.monotonic() - started,
        "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    })


if __name__ == "__main__":
    main()
