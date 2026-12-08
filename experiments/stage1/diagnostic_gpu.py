"""Run the fixed visual pairs and frozen audio features from a masked payload."""

import argparse
import hashlib
import json
import resource
import time
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, WhisperFeatureExtractor, WhisperModel

from experiments.stage1.diagnostic_inputs import AUDIO, VISUAL
from experiments.video.smoke import prepare
from reelgpt.run import digest, write_json

QUESTION = (
    "Describe only observable objects and actions and their order. Give any visible words "
    "and supporting times if available. State uncertainty and avoid inferring motives.\n"
    "Archived extracted text:\n"
)


def verify(payload):
    manifest = json.loads((payload / "manifest.json").read_text())
    if manifest["purpose"] != "private_diagnostic" or manifest["training_allowed"] is not False:
        raise ValueError("Unexpected permissions")
    if tuple(manifest["visual_order"]) != VISUAL or manifest["audio_offsets"] != {k: list(v) for k, v in AUDIO.items()}:
        raise ValueError("Unexpected clip selection")
    actual = {str(p.relative_to(payload)): digest(p) for p in payload.rglob("*")
              if p.is_file() and p != payload / "manifest.json"}
    if actual != manifest["files"]:
        raise ValueError("Invalid input hash or unexpected file")
    return digest(payload / "manifest.json")


def timing(function):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start, finish = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    began = time.perf_counter()
    start.record()
    value = function()
    finish.record()
    finish.synchronize()
    return value, {
        "gpu_interval_s": start.elapsed_time(finish) / 1000,
        "wall_s": time.perf_counter() - began,
        "allocated_bytes": torch.cuda.max_memory_allocated(),
        "reserved_bytes": torch.cuda.max_memory_reserved(),
        "device_used_bytes_after": torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0],
        "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


@torch.inference_mode()
def visual(payload, checkpoint, out):
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda").eval()
    video_id = model.config.video_token_id
    rows = []
    for ident in VISUAL:
        directory = payload / "visual" / ident
        prompt = QUESTION + json.loads((directory / "text.json").read_text())["text"]
        for frames in (0, 8):
            start = time.perf_counter()
            inputs, timestamps = prepare(processor, frames, directory, prompt=prompt)
            prep_s = time.perf_counter() - start
            token_count = (inputs["input_ids"] == video_id).sum().item()
            grid = inputs["video_grid_thw"].tolist() if frames else []
            inputs = inputs.to("cuda")
            tokens, metrics = timing(lambda: model.generate(
                **inputs, max_new_tokens=96, do_sample=False, use_cache=True,
            )[0, inputs["input_ids"].shape[-1]:])
            if metrics["allocated_bytes"] > 10 * 2**30:
                raise RuntimeError("Visual arm exceeded the planned allocated-memory bound")
            row = {
                "id": ident, "frames": frames, "frame_indices": list(range(frames)), "timestamps": timestamps,
                "question_and_input": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "processor_seconds": prep_s, "visual_tokens": token_count, "grid_thw": grid,
                "generated_token_ids": tokens.tolist(), "completion": processor.decode(tokens, skip_special_tokens=True),
                "input_tokens": inputs["input_ids"].shape[-1], "metrics": metrics, "dtype": "bfloat16",
            }
            write_json(out / f"{ident}-{frames}.json", row)
            rows.append(row)
    write_json(out / "visual.json", {"rows": rows})


def read_pcm(path):
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"Unexpected PCM format in {path.name}")
        raw = stream.readframes(stream.getnframes())
    if not 126400 <= len(raw) <= 128000:
        raise ValueError(f"Window differs from four seconds by over 50 ms in {path.name}")
    return raw


def pooled(states):
    return torch.cat([states.mean(dim=0), states.std(dim=0, correction=0)])


@torch.inference_mode()
def audio(payload, checkpoint, out):
    processor = WhisperFeatureExtractor.from_pretrained(checkpoint, local_files_only=True)
    encoder = WhisperModel.from_pretrained(checkpoint, local_files_only=True).get_encoder().to("cuda").eval()
    stride = encoder.conv1.stride[0] * encoder.conv2.stride[0]
    rows = []
    representations = {"whisper": [], "log_mel": []}
    for ident, offsets in AUDIO.items():
        for offset, silent in [(offset, False) for offset in offsets] + [(offsets[0], True)]:
            label = f"{ident}_{offset:02}" + ("_zero" if silent else "")
            raw = read_pcm(payload / "audio" / f"{ident}_{offset:02}.wav")
            if silent:
                raw = bytes(len(raw))
            features = processor(np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768,
                                 sampling_rate=16000, return_attention_mask=True, return_tensors="pt")
            mel_mask = features.attention_mask[0].bool()
            state_mask = mel_mask[::stride]
            states, metrics = timing(lambda: encoder(features.input_features.to("cuda")).last_hidden_state[0])
            if metrics["allocated_bytes"] > 4 * 2**30:
                raise RuntimeError("Audio arm exceeded the planned allocated-memory bound")
            valid_states = states.cpu()[state_mask]
            mel = features.input_features[0].T[mel_mask]
            embedding, mel_vector = pooled(valid_states), pooled(mel)
            if not torch.isfinite(valid_states).all():
                raise ValueError("Invalid encoder states")
            representations["whisper"].append(embedding)
            representations["log_mel"].append(mel_vector)
            feature_file = out / f"{label}.npz"
            np.savez_compressed(feature_file, states=valid_states.numpy(), embedding=embedding.numpy(),
                                log_mel=mel.numpy(), mel_vector=mel_vector.numpy(),
                                state_mask=state_mask.numpy(), mel_mask=mel_mask.numpy())
            row = {"id": ident, "window": label, "offset_s": offset, "digital_silence": silent,
                   "pcm_sha256": hashlib.sha256(raw).hexdigest(), "feature_sha256": digest(feature_file),
                   "samples": len(raw) // 2, "state_shape": list(valid_states.shape),
                   "mel_shape": list(mel.shape), "dtype": str(states.dtype), "metrics": metrics}
            write_json(out / f"{label}.json", row)
            rows.append(row)
    similarities = {}
    for name, vectors in representations.items():
        normalized = F.normalize(torch.stack(vectors))
        scores = normalized @ normalized.T
        neighbours = []
        for index, row in enumerate(rows):
            if row["digital_silence"]:
                continue
            ranked = sorted((j for j, other in enumerate(rows) if j != index and not other["digital_silence"]),
                            key=lambda j: (-scores[index, j].item(), j))
            neighbours.append({
                "window": row["window"], "order": [rows[j]["window"] for j in ranked],
                "same_clip_top1": rows[ranked[0]]["id"] == row["id"],
                "own_silence_similarity": next(scores[index, j].item() for j, other in enumerate(rows)
                                               if other["id"] == row["id"] and other["digital_silence"]),
            })
        similarities[name] = {"cosine_matrix": scores.tolist(), "neighbours": neighbours}
    write_json(out / "audio.json", {"rows": rows, "similarities": similarities})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("visual", "audio"))
    parser.add_argument("payload", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checksum = verify(args.payload)
    args.output.mkdir(parents=True)
    start = time.perf_counter()
    arms = {"visual": visual, "audio": audio}
    arms[args.arm](args.payload, args.checkpoint, args.output)
    write_json(args.output / "execution.json", {
        "wall_seconds": time.perf_counter() - start, "input_manifest_sha256": checksum,
        "device": torch.cuda.get_device_name(), "torch": torch.__version__,
        "cuda": torch.version.cuda, "checkpoint": args.checkpoint.name,
    })


if __name__ == "__main__":
    main()
