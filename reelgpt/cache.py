"""Populate or verify the standard Hugging Face cache for a pinned checkpoint."""

import argparse
import json
import re
import time
from pathlib import Path

from huggingface_hub import snapshot_download

from reelgpt.run import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("revision")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}", args.revision):
        parser.error("provide the full checkpoint commit SHA")

    started = time.monotonic()
    snapshot = Path(snapshot_download(
        args.model, revision=args.revision, cache_dir=args.cache_dir,
        allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja", "LICENSE*"],
        local_files_only=args.offline,
    ))
    fetched = time.monotonic()
    weights = list(snapshot.glob("*.safetensors"))
    if not weights or not (snapshot / "config.json").is_file():
        parser.error("cache must contain model config and safetensors weights")
    for index in snapshot.glob("*.safetensors.index.json"):
        required = set(json.loads(index.read_text())["weight_map"].values())
        if not all((snapshot / name).is_file() for name in required):
            parser.error("cache is missing a shard listed in the weights index")
    print(json.dumps({
        "base": {"id": args.model, "revision": args.revision},
        "snapshot_sha256": {
            str(path.relative_to(snapshot)): digest(path)
            for path in sorted(snapshot.rglob("*")) if path.is_file()
        },
        "cache_seconds": fetched - started,
        "hash_seconds": time.monotonic() - fetched,
    }, indent=2))


if __name__ == "__main__":
    main()
