"""Check the staged public tree, including historical public files, without network access."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from export import BASE, PUBLIC, ROOT, git


def grams(text):
    words = re.findall(r"[a-z0-9']+", text.lower())
    return (" ".join(words[i:i + 10]) for i in range(len(words) - 9))


def training_sequences():
    sequences = set()
    sources = sorted((ROOT / "corpora").rglob("corpus.jsonl"))
    if len(sources) < 10:
        raise ValueError("Missing historical corpora")
    for path in sources:
        for line in path.read_text().splitlines():
            sequences.update(grams(json.loads(line).get("training_text") or ""))
    rows = json.loads((ROOT / ".local/open-video/stage-b2-representations.json").read_text())
    if len(rows) < 128:
        raise ValueError("Incomplete B.2 input")
    for row in rows:
        sequences.update(grams(row["concat"]))
    print(f"Checking {len(sequences):,} unique ten-word sequences from {len(sources)} archives and {len(rows)} B.2 records")
    return sequences


def check_tree(tree):
    subprocess.run(["gitleaks", "dir", "--redact", "--no-banner", str(tree)], check=True)
    forbidden = re.compile(
        r"/home/(?!ec2-user)[a-z]|/Users/[A-Za-z]|github\.com/keremnv/reelgpt(?![-\w])"
        r"|\b(i|sg|vpc|subnet|lt|fleet|vol|ami)-[0-9a-f]{8,17}\b|arn:aws:[^\s]*:\d{12}:"
        r"|reelgpt-alt|reelgpt-gpu|AccountFullAccessRole|[\w.%+-]+@[\w.-]+\.[a-zA-Z]{2,}"
        r'|"(aws_account|instance_id|training_text|access_token)"\s*:\s*"[^"]+"'
        r"|https://[a-z0-9-]+\.trycloudflare\.com"
    )
    sequences = training_sequences()
    failures = []
    for path in tree.rglob("*"):
        name = path.relative_to(tree).as_posix()
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink {name}")
        if path.is_dir():
            continue
        if (path.name in ("corpus.jsonl", "HANDOVER.md") or path.name.startswith(".env")
                or {".local", "runs", ".aws"} & set(Path(name).parts)
                or path.suffix in ".pem .key .safetensors .pt .bin .mp4 .webm .mov .wav .mp3 .m4a .parquet .gz .zip .tar .pkl .npz .onnx".split()):
            failures.append(("unexpected file", name))
        text = path.read_text()
        if name == "tests/test_phase2.py":
            text = text.replace("alice@realdomain.test", "")
        if name in ("tests/test_pet.py", "tests/test_longitudinal.py"):
            text = re.sub(r'"training_text": "(?:A|B|C|a|One|Three)"', "", text)
        if forbidden.search(text):
            failures.append(("identifier or private field", name))
        if path.name not in ("attribution.jsonl", "uv.lock") and any(g in sequences for g in grams(text)):
            failures.append(("training overlap", name))
        if path.suffix != ".md":
            continue
        for link in re.findall(r"\]\(([^)\s]+)\)", text):
            if link.startswith(("https://", "http://")):
                continue
            relative, _, fragment = link.partition("#")
            target = (path.parent / relative).resolve() if relative else path
            if not target.is_relative_to(tree) or not target.exists():
                failures.append(("link", name, link))
            elif fragment and target.suffix == ".md":
                headings = re.findall(r"^#+\s+(.*)$", target.read_text(), re.M)
                if fragment not in {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}:
                    failures.append(("anchor", name, link))
    if failures:
        raise SystemExit("\n".join(map(str, failures)))
    print("Passed identifier, file, text overlap and local Markdown link checks")


def verify(out):
    if git(out, "remote", "get-url", "origin").strip() != PUBLIC or git(out, "rev-parse", "HEAD").strip() != BASE:
        raise SystemExit("Expected a staged release on the pinned public base")
    git(out, "diff", "--cached", "--check")
    git(out, "diff", "--exit-code")
    allowed = set(git(ROOT, "show", "HEAD:release/files.txt").splitlines())
    allowed.update(("DATA.md", "README.md", "THIRD_PARTY.md"))
    changed = set(git(out, "diff", "--cached", "--name-only", "--no-renames").splitlines())
    if not changed or changed - allowed or git(out, "diff", "--cached", "--name-only", "--diff-filter=D"):
        raise SystemExit("Review unexpected changes or deletions in the public index")
    with tempfile.TemporaryDirectory() as tmp:
        git(out, "checkout-index", "--all", "--prefix=" + tmp + os.sep)
        check_tree(Path(tmp).resolve())
    print("Reviewed tree", git(out, "write-tree").strip())


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve())
