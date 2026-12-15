"""Build a staged public diff in a fresh clone. Never push or merge private history."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = "https://github.com/keremnv/reelgpt-research.git"
BASE = "9c73967bf734292941840c537431636518dc540d"


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True)


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Review changed release input near {old!r}")
    return text.replace(old, new)


def prepare(name, text):
    if name.endswith("execution-receipt.json"):
        data = json.loads(text)
        keys = ("instance_type", "status", "new_1t_generations", "mt_generations",
                "verification_ok", "verification_total", "unstable_runs")
        rows = [{k: w[k] for k in keys} for w in data["workers"]]
        if any(row["unstable_runs"] for row in rows):
            raise ValueError("Review worker failures before exporting")
        return json.dumps({"workers": rows}, indent=2) + "\n"
    if name.endswith("stage-b3/summary.json"):
        data = json.loads(text)
        for key in list(data):
            if key.startswith("blinded_"):
                del data[key]
        return json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    if name.endswith("instagram.md"):
        return replace_once(text, "Can Kerem share", "Can you share")
    if name.endswith("0004-offline-b5u.md"):
        text = replace_once(text, "Kerem selected", "We selected")
        return replace_once(text, "This updates the adapter choice in [0003](0003-open-ended-learning.md)",
                            "This updates the earlier adapter choice")
    if name.endswith(("stage-b3-results.md", "stage-b3-protocol.md")):
        text = replace_once(text, "open-video-stage-b2-results.md", "research-path.md#what-b2-established")
        if name.endswith("protocol.md"):
            return text[:text.index("## Reproduction")] + """## Reproduction

Run `uv run --locked --extra cpu python -m pytest -q tests/test_open_video_stage_b3.py` from the root.
This checks the [adapter definitions](../experiments/open_video/stage_b3.py), layer shapes, run counts,
MLP-only attention updates and vocabulary arithmetic. The worker-input test skips without private files.
The [training runner](../experiments/open_video/stage_b2_run.py) is available for inspection.
Full training requires withheld B.2 payloads and evaluation data. See [data scope](../DATA.md).
"""
        return text[:text.index("The four successful g6.xlarge workers")] + """The four successful workers cost an estimated $3.16 through termination at list rates.
Including an allowance for an interrupted attempt brings the estimate to $5.02.
The published receipt contains verification counts. Raw replies and checkpoints remain private.
"""
    return text


def export(out):
    if out.exists():
        raise SystemExit("Use a new destination directory")
    rev = git(ROOT, "rev-parse", "HEAD").strip()

    def read(path):
        return git(ROOT, "show", f"{rev}:{path}")

    files = read("release/files.txt").splitlines()
    git(ROOT, "clone", "--quiet", "--single-branch", "--branch", "main", PUBLIC, str(out))
    if git(out, "rev-parse", "HEAD").strip() != BASE:
        raise SystemExit("Public main changed. Review the new base before updating BASE.")
    git(out, "switch", "-c", "release/offline-pet")
    email = git(ROOT, "config", "user.email").strip()
    if not email.endswith("@users.noreply.github.com"):
        raise SystemExit("Set a GitHub noreply address in the source repository")
    git(out, "config", "--local", "user.email", email)
    for name in files:
        if not name or Path(name).is_absolute() or ".." in Path(name).parts or name.startswith("."):
            raise ValueError(name)
        mode = git(ROOT, "ls-tree", rev, "--", name).split()[0]
        if mode not in ("100644", "100755"):
            raise ValueError(name)
        path = out / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(prepare(name, read(name)))
        path.chmod(int(mode[-3:], 8))
    for name in ("README.md", "DATA.md", "THIRD_PARTY.md"):
        path = out / name
        text = read("release/public/" + name)
        if name == "DATA.md":
            title, body = path.read_text().split("\n", 1)
            marker = "\n## Original Qwen release\n"
            if marker in body:
                body = body.split(marker, 1)[1]
            text = title + "\n\n" + text + marker + body
        if name == "THIRD_PARTY.md":
            previous = path.read_text().split("\n## Gemma and media additions\n", 1)[0]
            text = previous.rstrip() + "\n\n" + text
        path.write_text(text)
    git(out, "add", "--", *files, "README.md", "DATA.md", "THIRD_PARTY.md")
    git(out, "diff", "--cached", "--check")
    print(git(out, "diff", "--cached", "--shortstat").strip())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 release/export.py NEW_DIRECTORY")
    export(Path(sys.argv[1]).resolve())
