#!/usr/bin/env bash
# Emit lane exits, run failures and a progress line every sync; sync results locally every 10 min.
cd "$(dirname "$0")"
seen_lanes=0; seen_fail=0; last_sync=0
while true; do
  out=$(bash ./read-worker.sh 'cd reelgpt-phase2 && cat logs/lanes.log; echo ===; grep -h "FAILED\|Traceback\|OutOfMemory\|CUDA out of memory" logs/lane*.log logs/plasticity.log logs/baselines.log 2>/dev/null; echo ===; ls results/runs/reports 2>/dev/null | wc -l; tail -1 logs/gpu.csv' 2>/dev/null) || { echo "ssh failed $(date -u +%T)"; sleep 60; continue; }
  lanes=$(awk '/^===/{exit} {print}' <<<"$out")
  fails=$(awk '/^===/{n++; next} n==1' <<<"$out")
  rest=$(awk '/^===/{n++; next} n==2' <<<"$out" | tr '\n' ' ')
  n=$(wc -l <<<"$lanes"); if (( n > seen_lanes )); then tail -n $((n-seen_lanes)) <<<"$lanes"; seen_lanes=$n; fi
  f=$(grep -c . <<<"$fails"); if (( f > seen_fail )); then tail -n $((f-seen_fail)) <<<"$fails" | sed 's/^/FAIL: /'; seen_fail=$f; fi
  now=$(date +%s)
  if (( now - last_sync >= 600 )); then
    bash ./sync.sh >/dev/null 2>&1 && echo "synced $(date -u +%T) reports+gpu: $rest" || echo "sync failed $(date -u +%T)"
    last_sync=$now
  fi
  grep -q 'ALL LANES DONE' <<<"$lanes" && { echo "ALL DONE"; exit 0; }
  sleep 60
done
