#!/usr/bin/env bash
# Phase 2b worker setup: rebuild pinned image, cache Qwen checkpoints only (PeerTube ASR already done in
# Stage A and synced), rebuild the matrix deterministically and verify it is byte-identical to Stage A's.
set -euo pipefail
cd "$HOME/reelgpt-phase2"
mkdir -p work cache results/matrix
tar -xzf code.tar.gz -C work
tar -xzf pt-corpus.tar.gz -C .   # -> corpora/peertube-ingested

echo "[$(date -uIseconds)] Building pinned CUDA image reelgpt:phase0b-cuda..."
( cd work && sudo docker build --platform linux/amd64 --build-arg BACKEND=cuda \
    --build-arg SOURCE_REVISION="$(cat ../source-revision)" -t reelgpt:phase0b-cuda . ) > image-build.log 2>&1
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader

echo "[$(date -uIseconds)] Caching pinned Qwen checkpoints..."
sudo docker run --rm -e HF_HUB_CACHE=/cache -v "$PWD/cache:/cache" reelgpt:phase0b-cuda python -c "
from huggingface_hub import snapshot_download
for repo, rev in [('Qwen/Qwen2.5-1.5B-Instruct', '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'),
                  ('Qwen/Qwen2.5-1.5B', '8faed761d45a263340a0528343f099c05c9a4323')]:
    print('Cached', repo, snapshot_download(repo_id=repo, revision=rev, ignore_patterns=['*.bin', '*.msgpack', '*.h5', 'flax_*', 'tf_*', 'rust_*']), flush=True)
"

echo "[$(date -uIseconds)] Rebuilding Phase 2 matrix..."
sudo docker run --rm --network none -w /work \
  -v "$PWD/work:/work:ro" -v "$PWD/corpora:/corpora:ro" -v "$PWD/results:/results" \
  reelgpt:phase0b-cuda python -m experiments.phase2.build_matrix \
  --common-pile-root /work/corpora/phase2/common-pile \
  --peertube-corpus /corpora/peertube-ingested/corpus.jsonl \
  --out-dir /results/matrix
sha256sum results/matrix/matrix.json matrix-reference.json
cmp results/matrix/matrix.json matrix-reference.json
echo "[$(date -uIseconds)] SETUP OK: matrix identical to Stage A"
