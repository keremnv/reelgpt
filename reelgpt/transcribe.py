"""Produce optional timestamped English ASR observations from a local media file."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

from reelgpt.run import digest

MODEL = "openai/whisper-tiny.en"
REVISION = "87c7102498dcde7456f24cfd30239ca606ed9063"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    audio = subprocess.check_output([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(args.input),
        "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
    ])
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL, revision=REVISION, use_safetensors=True)
    transcribe = pipeline(
        "automatic-speech-recognition", model=model, tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor, device=-1, chunk_length_s=20,
    )
    result = transcribe(np.frombuffer(audio, dtype="<f4"), return_timestamps=True)
    print(json.dumps({
        "source": "model-generated transcript",
        "model": {"id": MODEL, "revision": REVISION},
        "input_sha256": digest(args.input),
        **result,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
