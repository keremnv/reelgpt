#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$HOME/reelgpt-stage1"
sha256sum --check bundle.sha256
mkdir -p work payload results cache
tar -xzf source.tar.gz -C work
tar -xzf payload.tar.gz -C payload
qwen_revision=89644892e4d85e24eaac8bacfd4f463576704203
whisper_revision=973afd24965f72e36ca33b3055d56a652f456b4d
fetch() {
  local model=$1 revision=$2 checksums=$3
  mkdir -p "cache/$revision"
  (
    cd "cache/$revision"
    while read -r checksum filename; do
      curl -fsSL --connect-timeout 10 --max-time 500 --retry 2 \
        "https://huggingface.co/$model/resolve/$revision/$filename" -o "$filename"
    done < "$checksums"
    sha256sum --check "$checksums"
  )
}
fetch Qwen/Qwen3-VL-2B-Instruct "$qwen_revision" "$PWD/work/infra/stage1/qwen.sha256" > results/qwen-fetch.log 2>&1 &
qwen_fetch=$!
fetch openai/whisper-small "$whisper_revision" "$PWD/work/infra/stage1/whisper.sha256" > results/whisper-fetch.log 2>&1 &
whisper_fetch=$!
(
  cd work
  sudo docker build --platform linux/amd64 --build-arg BACKEND=cuda \
    --build-arg SOURCE_REVISION="$(cat ../source-revision)" -t reelgpt:phase0b-cuda .
  sudo docker build --platform linux/amd64 -f experiments/associations/Dockerfile -t reelgpt:stage1-cuda .
) > results/image-build.log 2>&1 &
image_build=$!
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > results/gpu.csv
wait "$image_build"
sudo docker image inspect reelgpt:stage1-cuda --format '{{.Id}}' > results/image-id.txt
sudo docker run --rm --network none reelgpt:stage1-cuda uv pip freeze > results/python-versions.txt
cp source-revision bundle.sha256 results/
docker_run() {
  local seconds=$1
  shift
  timeout --kill-after=10s "${seconds}s" sudo docker run --rm --network none \
    --gpus device=0 --user "$(id -u):$(id -g)" -w /work -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -v "$PWD/work:/work:ro" -v "$PWD/cache:/cache:ro" -v "$PWD/payload:/payload:ro" \
    -v "$PWD/results:/results" reelgpt:stage1-cuda python "$@"
}
echo "[$(date -uIseconds)] Testing fresh-process recovery on the owned fixture."
docker_run 120 -m experiments.stage1.recovery /results/recovery > results/recovery.log 2>&1
wait "$qwen_fetch"
echo "[$(date -uIseconds)] Running four paired visual cases."
docker_run 390 -m experiments.stage1.diagnostic_gpu visual /payload "/cache/$qwen_revision" /results/visual > results/visual.log 2>&1
wait "$whisper_fetch"
echo "[$(date -uIseconds)] Running frozen audio encoding."
docker_run 180 -m experiments.stage1.diagnostic_gpu audio /payload "/cache/$whisper_revision" /results/audio > results/audio.log 2>&1
echo "[$(date -uIseconds)] GPU work complete."
