#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$HOME/reelgpt-stage1"
sha256sum --check bundle.sha256
mkdir -p work payload results checkpoint
tar -xzf source.tar.gz -C work
tar -xzf payload.tar.gz -C payload
if cmp -s payload/manifest.json work/experiments/gemma/protocol.json; then
  module=experiments.gemma.validate
  input=/payload/manifest.json
elif python3 -c 'import json, sys; sys.exit(json.load(open("payload/manifest.json")).get("experiment") != "gemma-e02-chunked-loss")'; then
  module=experiments.gemma.e02.memory_worker
  input=/payload
elif python3 -c 'import json, sys; sys.exit(json.load(open("payload/manifest.json")).get("experiment") != "gemma-e01-decode-e02-synthetic-update")'; then
  module=experiments.gemma.followup.run
  input=/payload
elif test -s payload/resume-manifest.json && python3 -c 'import json, sys; sys.exit(json.load(open("payload/resume-manifest.json")).get("experiment") != "gemma-open-video-stage-a-eval-resume")'; then
  test -s payload/arms.json && test -s payload/heldout.json && test -d payload/checkpoints
  module=experiments.open_video.stage_a_eval_resume
  input=/payload
elif test -s payload/recover-manifest.json && python3 -c 'import json, sys; sys.exit(json.load(open("payload/recover-manifest.json")).get("experiment") != "gemma-open-video-stage-b1-recover")'; then
  test -s payload/stream.json && test -s payload/heldout.json && test -d payload/b0_baseline
  module=experiments.open_video.stage_b1_recover
  input=/payload
elif python3 -c 'import json, sys; sys.exit(json.load(open("payload/manifest.json")).get("experiment") != "gemma-open-video-stage-b3")'; then
  test -s payload/source/streams.json && test -s payload/source/heldout.json && test -d payload/source/parent_checkpoints
  module=experiments.open_video.stage_b2_run
  input=/payload
elif python3 -c 'import json, sys; sys.exit(json.load(open("payload/manifest.json")).get("experiment") != "gemma-open-video-stage-b2")'; then
  test -s payload/streams.json && test -s payload/heldout.json && test -d payload/parent_checkpoints
  module=experiments.open_video.stage_b2_run
  input=/payload
elif python3 -c 'import json, sys; sys.exit(json.load(open("payload/manifest.json")).get("experiment") != "gemma-open-video-stage-b1")'; then
  test -s payload/stream.json && test -s payload/heldout.json && test -d payload/b0_baseline
  module=experiments.open_video.stage_b1_run
  input=/payload
elif python3 -c 'import json, sys; sys.exit(json.load(open("payload/manifest.json")).get("experiment") != "gemma-open-video-stage-a2")'; then
  test -s payload/arms.json && test -s payload/heldout.json
  module=experiments.open_video.stage_a2_run
  input=/payload
elif python3 -c 'import json, sys; sys.exit(json.load(open("payload/manifest.json")).get("experiment") != "gemma-open-video-stage-a1")'; then
  test -s payload/arms.json && test -s payload/heldout.json && test -d payload/parent_checkpoints
  module=experiments.open_video.stage_a1_run
  input=/payload
elif python3 -c 'import json, sys; sys.exit(json.load(open("payload/manifest.json")).get("experiment") != "gemma-open-video-stage-a")'; then
  test -s payload/arms.json && test -s payload/heldout.json
  module=experiments.open_video.stage_a_run
  input=/payload
else
  test -s payload/schedule.json && test -s payload/heldout.json
  module=experiments.gemma.e01.run
  input=/payload
fi
cp source-revision bundle.sha256 results/
cp work/infra/gemma/model.sha256 results/model.sha256
cp payload/manifest.json results/input-manifest.json
grep '^MemTotal:' /proc/meminfo > results/host-ram.txt
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > results/gpu.csv
read -r model revision < <(python3 -c 'import json; f=json.load(open("payload/manifest.json"))["foundation"]; print(f["id"], f["revision"])')
(
  cd checkpoint
  while read -r hash filename; do
    printf '[%s] Fetching %s\n' "$(date -uIseconds)" "$filename"
    curl -fsSL --connect-timeout 10 --max-time 720 --retry 1 \
      "https://huggingface.co/$model/resolve/$revision/$filename" -o "$filename"
  done < ../results/model.sha256
  sha256sum --check ../results/model.sha256
) > results/model-fetch.log 2>&1 &
fetch=$!
(
  cd work
  sudo docker build --platform linux/amd64 -f infra/gemma/Dockerfile -t reelgpt:gemma-validation experiments/gemma
) > results/image-build.log 2>&1 &
build=$!
wait "$build"
wait "$fetch"
sudo docker image inspect reelgpt:gemma-validation --format '{{.Id}}' > results/image-id.txt
sudo docker run --rm --network none reelgpt:gemma-validation uv pip freeze > results/python-versions.txt
run_gemma() {
  sudo docker run --rm --network none --gpus device=0 --user "$(id -u):$(id -g)" -w /work \
  -e "REELGPT_SOURCE_REVISION=$(cat source-revision)" -e HOME=/tmp \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e OMP_NUM_THREADS=2 \
  -v "$PWD/work:/work:ro" -v "$PWD/checkpoint:/checkpoint:ro" \
  -v "$PWD/payload:/payload:ro" -v "$PWD/results:/results" \
  reelgpt:gemma-validation python -m "$module" /checkpoint "$input" "$@"
}
if [[ $module == experiments.gemma.followup.run ]]; then
  mkdir results/e01-decode results/e02-memory
  status=0
  echo 'Running E01 decoding'
  run_gemma /results/e01-decode --mode decode > results/e01-decode/process.log 2>&1 || status=$?
  printf '%s\n' "$status" > results/e01-decode/status
  memory_status=0
  echo 'Running E02 synthetic memory check'
  run_gemma /results/e02-memory --mode memory > results/e02-memory/process.log 2>&1 || memory_status=$?
  printf '%s\n' "$memory_status" > results/e02-memory/status
  (( status == 0 && memory_status == 0 ))
else
  run_gemma /results
fi
