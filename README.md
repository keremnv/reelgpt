# ReelGPT

ReelGPT is an experimental AI pet. The research question is whether a small model develops observable habits and associations through weight or adapter updates after exposure to user-selected media. The eventual interaction surface is Instagram DMs, subject to media access and platform approval.

Phase 0 includes a local experiment runner, a synthetic adapter round trip, and a proposed AWS worker. See the [handover](HANDOVER.md), [learning research](docs/learning.md), [Instagram review](docs/instagram.md), and [decision log](docs/decisions/0001-phase-0.md).

The first local v0.1 text baseline is Qwen2.5-0.5B-Instruct with a fixed neutral chat prompt. See the [baseline decision](docs/decisions/0002-v0.1-text-baseline.md) for the pinned revision and the alternatives.

## Local setup

Use Linux x86-64 and uv 0.12.5. The Python version and dependency lock are checked in.

```bash
uv sync --locked --extra cpu
uv run --locked --extra cpu python -m pytest -q
uv run --locked --extra cpu cfn-lint -r eu-west-2 us-east-1 -t infra/storage.yml infra/worker.yml
for script in infra/*.sh; do bash -n "$script"; done

REELGPT_SOURCE_REVISION=$(git rev-parse HEAD) \
  uv run --locked --extra cpu python -m reelgpt.run \
  --id smoke-001 --config fixtures/smoke.json \
  --input fixtures/tokens.json --input fixtures/probes.json \
  -- python -m reelgpt.smoke
```

Run IDs are single-use. Choose a fresh ID for each attempt. The CPU fixture uses an untrained model with a synthetic token vocabulary and measures the mechanics of updating and replaying predictions. See the [artifact conventions](docs/experiments.md) and [AWS runbook](docs/aws.md).

## Data handling

Keep model files, raw media, DM payloads, account identifiers and credentials outside Git. Use synthetic or otherwise rights-cleared data for research. Project access is private. Upstream packages and checkpoints retain their own terms.
