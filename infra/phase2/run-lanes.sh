#!/usr/bin/env bash
# Phase 2b: run remaining Stage B-E items in 3 parallel lanes sharing the single L4.
# Each lane is its own container running the resumable orchestrator over a disjoint run-id list.
set -uo pipefail
cd "$HOME/reelgpt-phase2"
mkdir -p results/runs logs

nohup nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 5 > logs/gpu.csv 2>&1 &

run() {  # run <log-name> <comma-separated run ids>
  sudo docker run --rm --gpus device=0 --network none -w /work \
    -e HF_HUB_OFFLINE=1 -e HF_HUB_CACHE=/cache -e REELGPT_SOURCE_REVISION="$(cat source-revision)" \
    -v "$PWD/work:/work:ro" -v "$PWD/corpora:/corpora:ro" -v "$PWD/cache:/cache:ro" -v "$PWD/results:/results" \
    reelgpt:phase0b-cuda python -m experiments.phase2.run_matrix \
    /results/matrix/matrix.json /results/runs --device cuda --dtype bfloat16 --eval-batch-size 24 \
    --run-ids "$2" >> "logs/$1.log" 2>&1
  echo "[$(date -uIseconds)] $1 exited rc=$?" >> logs/lanes.log
}
j() { local IFS=,; echo "$*"; }

echo "[$(date -uIseconds)] baselines" >> logs/lanes.log
run baselines "$(j base-qwen25-1.5b-instruct base-qwen25-1.5b-base)"

PARENTS=(long500-final4_qv_r4-raw-3e4-s42 long500-all28_qv_r4-raw-1e4-s42 long500-all28_mlp_r4-raw-1e4-s42 long500-all28_all_r4-raw-1e4-s42)

lane1=( "${PARENTS[@]}"
  long500-final4_qv_r4-raw-3e4-s43 long500-all28_qv_r4-raw-1e4-s43 long500-all28_all_r4-raw-1e4-s43
  long500-final4_qv_r28_a56-raw-3e4-s42 long500-final4_qv_r28_a8-raw-3e4-s42 long500-all28_all_r16_a8-raw-1e4-s42
  long1000-all28_qv_r4-raw-1e4-s42
  q15base-mixed250-all28_all_r4-raw-1e4 q15base-informal-all28_all_r4-raw-1e4 q15base-formal-all28_all_r4-raw-1e4
  assoc-chat-all28_mlp_r4-1e4-paired-conflict assoc-chat-all28_mlp_r4-1e4-reversed-congruent )

lane2=( long500-all28_qv_r4-raw-3e4-s42 long500-final4_qv_r28_a56-raw-3e4-s43 long500-all28_attn_r13_a26-raw-1e4-s42
  long500-all28_all_r16_a32-raw-3e5-s42 long500-all28_all_r4-raw-1e4-s42-restore long1000-all28_all_r4-raw-3e5-s42
  stream-informal-final4_qv_r4-raw-3e4 stream-formal-final4_qv_r4-raw-3e4 stream-tech-final4_qv_r4-raw-3e4 stream-food-final4_qv_r4-raw-3e4
  retain-tech-final4_qv_r4-raw-3e4
  stream-informal-all28_all_r4-raw-1e4 stream-formal-all28_all_r4-raw-1e4 stream-tech-all28_all_r4-raw-1e4 stream-food-all28_all_r4-raw-1e4
  retain-tech-all28_all_r4-raw-1e4
  peertube-concat-all28_all_r4-raw-1e4 peertube-labelled-all28_all_r4-raw-1e4 peertube-temporal-all28_all_r4-raw-1e4 )

lane3=( obj-chat-final4_qv_r4-3e4 obj-chat-all28_all_r4-1e4 )
for m in raw raw_masked_cue chat; do for c in paired-congruent paired-conflict reversed-congruent; do
  lane3+=( "assoc-$m-all28_all_r4-1e4-$c" ); done; done
for cfg in final4_qv_r4-3e4 all28_attn_r13_a26-1e4; do for c in paired-congruent paired-conflict reversed-congruent; do
  lane3+=( "assoc-chat-$cfg-$c" ); done; done
lane3+=( assoc-chat-all28_mlp_r4-1e4-paired-congruent )

PLAST=()
for cfg in final4_qv_r4 all28_qv_r4 all28_mlp_r4 all28_all_r4; do
  for a in age0-restored age50-restored age250-restored age500-restored age500-freshopt; do PLAST+=( "plasticity-$cfg-$a" ); done
done

( run lane1 "$(j "${lane1[@]}")" ) &
( run lane2 "$(j "${lane2[@]}")" ) &
(
  run lane3 "$(j "${lane3[@]}")"
  for p in "${PARENTS[@]}"; do
    until [[ -f results/runs/$p/complete.json ]]; do sleep 20; done
  done
  run plasticity "$(j "${PLAST[@]}")"
) &
wait
echo "[$(date -uIseconds)] ALL LANES DONE" >> logs/lanes.log
