#!/usr/bin/env bash
# Pull reports, logs and lightweight run artefacts (no adapter/optimizer weights) from the worker.
# With --full also write a sha256/size manifest of all weight files on the worker first.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p collected
if [[ ${1:-} == --full ]]; then
  bash ./read-worker.sh 'cd reelgpt-phase2/results/runs && sudo find . -type f \( -name "*.safetensors" -o -name "*.pt" \) -exec sha256sum {} + > weights-sha256.txt; sudo find . -type f \( -name "*.safetensors" -o -name "*.pt" \) -printf "%s %p\n" > weights-sizes.txt'
fi
bash ./read-worker.sh 'cd reelgpt-phase2 && sudo tar -czf - --exclude="*.safetensors" --exclude="*.pt" --exclude="*.bin" results/runs logs setup.log 2>/dev/null' > collected/sync.tgz.part
mv collected/sync.tgz.part collected/sync.tgz
tar -xzf collected/sync.tgz -C collected
date -uIseconds > collected/last-sync.txt
ls collected/results/runs/reports | wc -l
