"""Create and inspect local synthetic media with FFmpeg."""

import argparse
import json
import re
import subprocess
from pathlib import Path

from reelgpt.run import digest, write_json


def ffmpeg(*args, capture=False):
    return subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-n", *map(str, args)],
        check=True, capture_output=capture,
    )


def fixture(output):
    output.mkdir(parents=True)
    for name, color, motion, sound in (
        ("square-tone", "blue", "20+48*t", "sine=frequency=440:sample_rate=16000"),
        ("square-speech", "orange", "160-36*t", "flite=text=A square moves across the screen.:voice=slt"),
    ):
        path = output / f"{name}.mp4"
        ffmpeg(
            "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=white:s=224x160:r=8",
            "-f", "lavfi", "-i", f"color=c={color}:s=44x44:r=8",
            "-f", "lavfi", "-i", sound,
            "-filter_complex",
            f"[0:v][1:v]overlay=x='{motion}':y=62,drawtext=font=DejaVu Sans:text=ReelGPT fixture:x=8:y=8",
            "-t", "4", "-af", "apad", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-threads:v", "1", "-c:a", "aac", "-ar", "16000", path,
        )
    write_json(output / "fixture.json", {
        "source": "generated fixture recipe",
        "files": {path.name: digest(path) for path in sorted(output.glob("*.mp4"))},
        "scripted_speech": "A square moves across the screen.",
    })


def inspect(path):
    data = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path),
    ])
    return {"source": "ffprobe metadata", "sha256": digest(path), "metadata": json.loads(data)}


def frames(path, directory, stride):
    directory.mkdir(parents=True)
    completed = ffmpeg(
        "-i", path, "-vf", f"select=not(mod(n\\,{stride})),showinfo",
        "-fps_mode", "vfr", "-threads:v", "1", directory / "frame-%04d.png", capture=True,
    )
    timestamps = re.findall(r"\bn:\s*\d+\s+pts:\s*-?\d+\s+pts_time:([\d.e+-]+)", completed.stderr.decode())
    images = sorted(directory.glob("frame-*.png"))
    if not images or len(images) != len(timestamps):
        raise RuntimeError("Could not match extracted frames with decoded timestamps")
    write_json(directory / "frames.json", {
        "source": "decoded video frame PTS in seconds",
        "input_sha256": digest(path),
        "frames": [
            {"file": image.name, "seconds": float(timestamp), "sha256": digest(image)}
            for image, timestamp in zip(images, timestamps)
        ],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fixture").add_argument("output", type=Path)
    commands.add_parser("inspect").add_argument("input", type=Path)
    frame_parser = commands.add_parser("frames")
    audio_parser = commands.add_parser("audio")
    for command in (frame_parser, audio_parser):
        command.add_argument("input", type=Path)
        command.add_argument("output", type=Path)
    frame_parser.add_argument("--stride", type=int, default=8, help="Keep one of every N decoded frames")
    args = parser.parse_args()
    if args.command == "fixture":
        fixture(args.output)
    elif args.command == "inspect":
        print(json.dumps(inspect(args.input), indent=2))
    elif args.command == "frames":
        if args.stride < 1:
            parser.error("frame stride must be positive")
        frames(args.input, args.output, args.stride)
    else:
        ffmpeg("-loglevel", "error", "-i", args.input, "-map", "0:a:0", "-ac", "1", "-ar", "16000", args.output)


if __name__ == "__main__":
    main()
