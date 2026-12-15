"""Create, feed, develop and chat with a private offline ReelGPT pet."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from uuid import uuid4

from reelgpt.run import digest, write_json

ROOT = Path(__file__).resolve().parents[1]
RECIPE = dict(arm="B5u", revision="4adf15748de9e1a0097b6274cee9c15836c41c37",
              seed=42, lr=0.0003, max_tokens=2048, format=1)


def read(path):
    return json.loads(path.read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, data):
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        temp = Path(staging) / "new"
        write_json(temp, data)
        with temp.open("rb") as f:
            os.fsync(f.fileno())
        temp.replace(path)
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class Pet:
    def __init__(self, root, name):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
            raise ValueError("Use a short pet name with letters, digits, underscores or hyphens.")
        self.folder = root / name
        if self.folder.is_symlink():
            raise ValueError("Pet directory cannot be a symbolic link")
        self.index = self.folder / "pet.json"

    def create(self):
        self.folder.mkdir(mode=0o700, parents=True)
        atomic(self.index, dict(name=self.folder.name, pet_id=uuid4().hex, created=now(),
                                recipe=RECIPE, receipts=[], versions=[], active=0, job=None, history=[]))

    def state(self):
        s = read(self.index)
        if s["recipe"] != RECIPE or s["name"] != self.folder.name:
            raise ValueError("Pet identity or learner configuration mismatch")
        return s

    @contextmanager
    def writer(self):
        with (self.folder / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield self.state()

    def feed(self, observation, key=None):
        with self.writer() as s:
            if key:
                for r in s["receipts"]:
                    if r["key"] == key:
                        if read(self.folder / r["file"]) != observation:
                            raise ValueError("Submission key already used for different content")
                        return r
            file = self.folder / f"experience-{uuid4().hex}.json"
            atomic(file, observation)
            r = dict(ordinal=len(s["receipts"]) + 1, key=key, received=now(), file=file.name,
                     sha256=digest(file), status="pending" if observation["training_text"] else "textless")
            s["receipts"].append(r)
            atomic(self.index, s)
            return r

    def checkpoint(self, s, version):
        if version == 0:
            return None
        if not 0 < version <= len(s["versions"]):
            raise ValueError("Unknown version")
        v = s["versions"][version - 1]
        path = self.folder / v["folder"]
        if digest(path / "manifest.json") != v["sha256"]:
            raise ValueError("Checkpoint manifest changed")
        from experiments.gemma.validate import verify_checkpoint
        verify_checkpoint(path, self.contract(s, version, v["bundle"]), v["step"])
        return path

    @staticmethod
    def contract(s, version, bundle):
        parent = s["versions"][version - 2]["sha256"] if version > 1 else None
        return dict(pet_id=s["pet_id"], version=version, parent=parent, recipe=RECIPE, bundle=bundle)

    def learn(self, runtime):
        with self.writer() as s:
            parent = len(s["versions"])
            if parent != s["active"]:
                raise ValueError("Promote the pending candidate or restore the latest version before learning.")
            checkpoint = self.checkpoint(s, parent)
            step = s["versions"][-1]["step"] if parent else 0
            if not s["job"]:
                pending = [r for r in s["receipts"] if r["status"] == "pending"]
                if not pending:
                    raise ValueError("Nothing new to learn")
                entries = []
                for r in pending:
                    file = self.folder / r["file"]
                    if digest(file) != r["sha256"]:
                        raise ValueError("Experience changed")
                    ids = runtime.encode(read(file)["training_text"])
                    if not ids:
                        raise ValueError("Empty training sequence")
                    width = RECIPE["max_tokens"] - 2
                    for start in range(0, len(ids), width):
                        entries.append(dict(ordinal=r["ordinal"], source=r["sha256"],
                                            offset=start, tokens=ids[start:start + width]))
                file = self.folder / f"bundle-{uuid4().hex}.json"
                atomic(file, entries)
                s["job"] = dict(file=file.name, sha256=digest(file), cursor=0, progress=None)
                atomic(self.index, s)
            job = s["job"]
            file = self.folder / job["file"]
            if digest(file) != job["sha256"]:
                raise ValueError("Training bundle changed")
            entries = read(file)
            contract = self.contract(s, parent + 1, job["sha256"])
            if job["cursor"]:
                if not re.fullmatch(r"checkpoint-[a-f0-9]{32}", job["progress"]):
                    raise ValueError("Invalid checkpoint path")
                if any(v["folder"] == job["progress"] for v in s["versions"]):
                    raise ValueError("Scratch checkpoint aliases a published version")
                from experiments.gemma.validate import verify_checkpoint
                checkpoint = self.folder / job["progress"]
                if digest(checkpoint / "manifest.json") != job["manifest"]:
                    raise ValueError("Interrupted checkpoint changed")
                verify_checkpoint(checkpoint, contract, step + job["cursor"])
            runtime.load(checkpoint, training=True)
            if checkpoint:
                runtime.check(step + job["cursor"])
            for i in range(job["cursor"], len(entries)):
                entry = entries[i]
                print(f"Learning exposure {i+1}/{len(entries)}", file=sys.stderr, flush=True)
                loss = runtime.update(entry["tokens"], step + i + 1)
                target = self.folder / f"checkpoint-{uuid4().hex}"
                runtime.save(target, contract, step + i + 1)
                previous = job["progress"]
                job.update(cursor=i + 1, progress=target.name, manifest=digest(target / "manifest.json"))
                job.setdefault("losses", []).append(loss)
                if i + 1 == len(entries):
                    version = dict(version=parent + 1, step=step + len(entries), folder=target.name,
                                   sha256=job["manifest"], bundle=job["sha256"], file=job["file"],
                                   supervised_tokens=sum(len(e["tokens"]) + 1 for e in entries),
                                   losses=job["losses"], created=now(), approved=False)
                    s["versions"].append(version)
                    self.checkpoint(s, parent + 1)
                    for e in entries:
                        s["receipts"][e["ordinal"] - 1]["status"] = "learned"
                    s["job"] = None
                atomic(self.index, s)
                if previous:
                    # Only discard the superseded scratch checkpoint of this job.
                    shutil.rmtree(self.folder / previous)
            return parent + 1

    def select(self, version, promote=False):
        with self.writer() as s:
            if s["job"]:
                raise ValueError("Finish the interrupted bundle first")
            self.checkpoint(s, version)
            if promote:
                if not version or version != len(s["versions"]) or s["versions"][-1]["approved"]:
                    raise ValueError("Choose the current unapproved candidate")
                s["versions"][-1]["approved"] = True
            elif version and not s["versions"][version - 1]["approved"]:
                raise ValueError("Only approved versions can be restored")
            s["active"] = version
            s["history"].append(dict(version=version, action="promote" if promote else "restore", at=now()))
            atomic(self.index, s)

    def status(self):
        s = self.state()
        versions = s["versions"]
        last = versions[-1] if versions else {}
        return dict(name=s["name"], arm=RECIPE["arm"], submissions=len(s["receipts"]),
                    pending=sum(r["status"] == "pending" for r in s["receipts"]),
                    textless=sum(r["status"] == "textless" for r in s["receipts"]),
                    exposures=last.get("step", 0) + (s["job"] or {}).get("cursor", 0),
                    active=s["active"], latest=len(versions), interrupted=bool(s["job"]),
                    candidate=last.get("version") if not last.get("approved") else None)


def observation(args):
    if args.video:
        from reelgpt.ingest import ingest_video_item, WhisperTranscriber, RapidOCREngine
        source = digest(args.video)
        result = ingest_video_item(
            args.video, experience_id=source, provenance={"sha256": source},
            raw_caption=args.caption,
            external_subtitles_text=args.subtitles.read_text() if args.subtitles else None,
            transcriber=WhisperTranscriber(local_files_only=True) if args.asr else None,
            ocr_engine=RapidOCREngine() if args.ocr else None,
        )
        result["raw_caption"] = args.caption
        return result
    if args.caption or args.subtitles or args.asr or args.ocr:
        raise ValueError("Media options require --video")
    text = args.file.read_text() if args.file else args.text
    if not text.strip():
        raise ValueError("Feed some non-empty text")
    return dict(kind="text", raw=text, training_text=text.strip(), representation="raw-v1")


def chat(pet, runtime, version, message, limit):
    if message is None:
        print("Chat stays in memory. Use /reset to start fresh or /quit to exit.")
    history = []
    loaded = None
    while True:
        try:
            prompt = message if message is not None else input("You > ")
        except EOFError:
            break
        if prompt == "/quit":
            break
        if prompt == "/reset":
            history.clear()
            if message is not None:
                break
            continue
        if not prompt.strip():
            if message is not None:
                raise ValueError("Empty chat message")
            continue
        state = pet.state()
        current = state["active"] if version is None else version
        if current != loaded:
            runtime.load(pet.checkpoint(state, current))
            loaded = current
        turn = {"role": "user", "content": prompt}
        try:
            reply = runtime.reply(history + [turn], limit)
        except ValueError as exc:
            if message is not None:
                raise
            print(exc)
            continue
        print(f"{state['name']} [v{current}] > {reply}", flush=True)
        if message is not None:
            break
        history = (history + [turn, {"role": "assistant", "content": reply}])[-12:]


def main():
    parser = argparse.ArgumentParser(prog="./pet", description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / ".local/pets")
    parser.add_argument("--model", type=Path, default=ROOT / ".local/pet-model")
    parser.add_argument("name")
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("create", help="Start a new pet with the frozen foundation")
    subs.add_parser("status", help="Show the queue, exposures and active version")
    subs.add_parser("learn", help="Train on pending experiences or resume an interrupted bundle")
    feed = subs.add_parser("feed", help="Queue a text or video submission")
    source = feed.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--file", type=Path)
    source.add_argument("--video", type=Path)
    feed.add_argument("--key", help="Delivery ID for idempotent retries")
    feed.add_argument("--caption")
    feed.add_argument("--subtitles", type=Path)
    feed.add_argument("--asr", action="store_true", help="Use cached Whisper")
    feed.add_argument("--ocr", action="store_true", help="Use local RapidOCR")
    talk = subs.add_parser("chat", help="Chat with the active version or preview a candidate")
    talk.add_argument("--version", type=int, help="Preview a specific version, including a candidate")
    talk.add_argument("--message")
    talk.add_argument("--limit", type=int, default=128)
    subs.add_parser("promote", help="Approve and activate a candidate").add_argument("version", type=int)
    subs.add_parser("restore", help="Switch to an approved version or base 0").add_argument("version", type=int)
    args = parser.parse_args()
    try:
        pet = Pet(args.root, args.name)
        if args.action != "create" and not pet.index.is_file():
            raise ValueError(f"No pet named {args.name}. Run ./pet {args.name} create first.")
        if args.action == "create":
            pet.create()
        elif args.action == "feed":
            receipt = pet.feed(observation(args), args.key)
            print(f"Submission {receipt['ordinal']} · {receipt['status']}")
        elif args.action in ("promote", "restore"):
            pet.select(args.version, promote=args.action == "promote")
        elif args.action in ("learn", "chat"):
            status = pet.status()
            if args.action == "learn":
                if status["active"] != status["latest"]:
                    raise ValueError("Promote the pending candidate or restore the latest version first.")
                if not status["pending"]:
                    raise ValueError("Nothing new to learn")
            elif args.version is not None and not 0 <= args.version <= status["latest"]:
                raise ValueError("Unknown version")
            if not (args.model / "model.safetensors").is_file():
                raise ValueError("Missing model. Run bash infra/gemma/cache-local.sh first.")
            print("Checking local Gemma weights…", file=sys.stderr, flush=True)
            from reelgpt.pet_gemma import Gemma
            runtime = Gemma(args.model, RECIPE)
            if args.action == "learn":
                v = pet.learn(runtime)
                print(f"Candidate v{v} ready. Preview with chat --version {v} before promote {v}.")
            else:
                if not 1 <= args.limit <= 512:
                    raise ValueError("Use a reply limit between 1 and 512 tokens")
                chat(pet, runtime, args.version, args.message, args.limit)
                return
        print(json.dumps(pet.status(), indent=2))
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
