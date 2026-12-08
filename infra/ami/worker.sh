#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$HOME/reelgpt-stage1"
sha256sum --check bundle.sha256
mkdir -p work payload results cache
tar -xzf source.tar.gz -C work
tar -xzf payload.tar.gz -C payload
revision=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
checkpoint="$PWD/cache/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/$revision"
mkdir -p "$checkpoint"
(
  limited_checksums="$PWD/work/infra/ami/qwen.sha256"
  cd "$checkpoint"
  while read -r checksum filename; do
    curl -fsSL --connect-timeout 10 --max-time 500 --retry 2 \
      "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/$revision/$filename" -o "$filename"
  done < "$limited_checksums"
  sha256sum --check "$limited_checksums"
) > results/qwen-fetch.log 2>&1 &
fetch=$!
(
  cd work
  sudo docker build --platform linux/amd64 --build-arg BACKEND=cuda \
    --build-arg SOURCE_REVISION="$(cat ../source-revision)" -t reelgpt:ami-cuda .
) > results/image-build.log 2>&1 &
build=$!
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > results/gpu.csv
wait "$build"
wait "$fetch"
sudo docker image inspect reelgpt:ami-cuda --format '{{.Id}}' > results/image-id.txt
sudo docker run --rm --network none reelgpt:ami-cuda uv pip freeze > results/python-versions.txt
cp source-revision bundle.sha256 results/
for arm in base seed-42 seed-43; do
  echo "[$(date -uIseconds)] Starting $arm"
  timeout --kill-after=10s 540s sudo docker run --rm --network none \
    --gpus device=0 --user "$(id -u):$(id -g)" -w /work \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_HUB_CACHE=/cache \
    -e HOME=/tmp -e OMP_NUM_THREADS=2 \
    -v "$PWD/work:/work:ro" -v "$PWD/cache:/cache:ro" -v "$PWD/payload:/payload:ro" \
    -v "$PWD/results:/results" reelgpt:ami-cuda \
    python -m experiments.ami.run /payload /results "$arm" > "results/$arm.log" 2>&1
  echo "[$(date -uIseconds)] Finished $arm"
done
