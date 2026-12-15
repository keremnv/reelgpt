"""Loopback-only video inbox for the offline pet."""

import argparse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile
from threading import Lock
from urllib.parse import parse_qs, unquote, urlsplit
import webbrowser

from reelgpt.ingest import (
    RapidOCREngine, WhisperTranscriber, finalize_staged_item, stage_video_item,
)
from reelgpt.pet import Pet, ROOT, read

MAX_BYTES = 250 * 1024**2
MAX_SECONDS = 300
PAGE = Path(__file__).with_name("upload.html")


@lru_cache(maxsize=1)
def speech():
    return WhisperTranscriber(local_files_only=True)


@lru_cache(maxsize=1)
def ocr():
    return RapidOCREngine(threads=2)


def inspect_clip(path):
    # Exclude playlists, remote protocols and audio-only uploads before extraction.
    raw = subprocess.run([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file",
        "-format_whitelist", "mov,matroska,webm", "-show_format", "-show_streams",
        "-of", "json", str(path),
    ], check=True, capture_output=True, timeout=15)
    info = json.loads(raw.stdout)
    duration = float(info.get("format", {}).get("duration") or 0)
    if not math.isfinite(duration) or not 0 < duration <= MAX_SECONDS:
        raise ValueError("Choose a video up to five minutes long.")
    videos = [s for s in info["streams"] if s["codec_type"] == "video"
              and not s.get("disposition", {}).get("attached_pic")]
    if not videos or any(not 0 < s.get("width", 0) * s.get("height", 0) <= 4096 * 2160 for s in videos):
        raise ValueError("Choose a video with a picture up to 4K.")


def extract(path, caption, transcribe, read_screen):
    inspect_clip(path)
    staged = stage_video_item(
        path, audio_dir=path.parent, experience_id="upload", provenance={"source": "local-upload"},
        raw_caption=caption, ocr_engine=ocr() if read_screen else None, extract_audio=transcribe,
    )
    if transcribe and staged["media"]["has_audio"] and not staged["audio_file"]:
        raise ValueError("Audio decoding failed. Retry without speech or use another clip.")
    record = finalize_staged_item(
        staged, audio_dir=path.parent, transcriber=speech() if staged["audio_file"] else None,
    )
    record["experience_id"] = staged["media"]["media_sha256"]
    record["raw_caption"] = caption
    return record


def describe(pet, receipt):
    record = read(pet.folder / receipt["file"])
    return dict(ordinal=receipt["ordinal"], status=receipt["status"],
                text=record["training_text"] or "", channels=record.get("included_channels", ["text"]))


def pets(root):
    return sorted(p.name for p in root.glob("*") if not p.is_symlink() and (p / "pet.json").is_file()
                  and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", p.name))


class Inbox(ThreadingHTTPServer):
    def __init__(self, root, port):
        super().__init__(("127.0.0.1", port), Handler)
        self.root = root
        self.extract_lock = Lock()
        self.host = f"127.0.0.1:{self.server_port}"


class Handler(BaseHTTPRequestHandler):
    timeout = 90

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            # Navigating away during extraction may close an already committed delivery.
            pass

    def log_message(self, *args):
        pass  # Keep private names out of access logs.

    def send(self, status, data):
        html = isinstance(data, bytes)
        body = data if html else json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; media-src blob:; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            return self.send(403, {"error": "Use the local URL."})
        url = urlsplit(self.path)
        if url.path == "/":
            return self.send(200, PAGE.read_bytes())
        if url.path != "/pets":
            return self.send(404, {})
        names = pets(self.server.root)
        name = parse_qs(url.query).get("name", [""])[0]
        response = dict(names=names)
        if name in names:
            pet = Pet(self.server.root, name)
            state = pet.state()
            response.update(status=pet.status(), recent=[describe(pet, r)
                            for r in reversed(state["receipts"][-12:])])
        self.send(200, response)

    def do_POST(self):
        if (self.headers.get("Host") != self.server.host
                or self.headers.get("Origin") != "http://" + self.server.host
                or self.headers.get("X-ReelGPT") != "upload"):
            return self.send(403, {"error": "Open the local upload page first."})
        url = urlsplit(self.path)
        try:
            pet = Pet(self.server.root, parse_qs(url.query).get("name", [""])[0])
            if url.path == "/create":
                pet.create()
                return self.send(201, pet.status())
            if url.path != "/feed" or not pet.index.is_file():
                return self.send(404, {"error": "Choose an existing pet."})
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BYTES:
                return self.send(413, {"error": "Choose a video up to 250 MiB."})
            key = self.headers.get("X-Delivery", "")
            if not re.fullmatch("[a-f0-9-]{36}", key):
                raise ValueError("Invalid delivery ID.")
            caption = unquote(self.headers.get("X-Caption", "")).strip()
            if len(caption) > 2200:
                raise ValueError("Shorten the caption to 2,200 characters.")
            with self.server.extract_lock, tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "clip.mp4"
                with path.open("wb") as f:
                    while length:
                        chunk = self.rfile.read(min(length, 1024**2))
                        if not chunk:
                            raise ValueError("Upload interrupted.")
                        length -= len(chunk)
                        f.write(chunk)
                record = extract(path, caption, self.headers.get("X-Speech") == "1",
                                 self.headers.get("X-Screen") == "1")
                receipt = pet.feed(record, "upload-" + key)
                result = describe(pet, receipt)
        except FileExistsError:
            return self.send(409, {"error": "That pet name is taken."})
        except (ValueError, subprocess.SubprocessError) as exc:
            message = str(exc) if isinstance(exc, ValueError) else "Could not read this video. Try MP4, MOV or WebM."
            return self.send(400, {"error": message})
        except (OSError, ImportError, RuntimeError):
            return self.send(422, {"error": "Extraction failed. Check local model setup or turn off speech and screen text."})
        self.send(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / ".local/pets")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    with Inbox(args.root, args.port) as server:
        url = f"http://{server.host}/"
        print(f"ReelGPT media inbox · {url}", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
