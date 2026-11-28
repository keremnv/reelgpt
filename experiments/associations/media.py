"""Render rights-cleared motion fixtures, transcode, then recover decoded frame PTS."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

from reelgpt.media import frames
from reelgpt.run import digest, write_json


def render(directory, event, heldout):
    for index in range(16):
        image = Image.new("RGB", (224, 160), "#f1efe8" if heldout else "#ffffff")
        draw = ImageDraw.Draw(image)
        if event == 0:
            x, y = 12 + index * 10, 75 if heldout else 58
            draw.rectangle((x, y, x + 38, y + 38), fill="#195dcc")
        else:
            x, y = (115 if heldout else 92), 116 - index * 7
            draw.ellipse((x, y, x + 38, y + 38), fill="#f37814")
        image.save(directory / f"{index:04d}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    manifest = {}
    design = json.loads(Path(__file__).with_name("design.json").read_text())
    for event, clip in enumerate(design["clips"]):
        for heldout in (False, True):
            name = clip["id"] + ("-heldout" if heldout else "")
            video = args.output / f"{name}.mp4"
            with tempfile.TemporaryDirectory() as scratch:
                render(Path(scratch), event, heldout)
                subprocess.run([
                    "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-framerate", "8", "-i", f"{scratch}/%04d.png", "-c:v", "libx264",
                    "-threads:v", "1", "-pix_fmt", "yuv420p", str(video),
                ], check=True)
            frames(video, args.output / name, stride=1)
            frame_manifest = args.output / name / "frames.json"
            manifest[name] = {
                "video_sha256": digest(video),
                "frame_manifest_sha256": digest(frame_manifest),
                "description": clip["description"], "heldout": heldout,
            }
    write_json(args.output / "manifest.json", {
        "provenance": design["provenance"],
        "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
        "clips": manifest,
    })


if __name__ == "__main__":
    main()
