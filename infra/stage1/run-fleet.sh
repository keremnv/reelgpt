#!/usr/bin/env bash
set -euo pipefail
umask 077
export AWS_PROFILE=reelgpt-alt AWS_DEFAULT_REGION=us-east-1 AWS_PAGER=""
export REELGPT_AWS_ACCOUNT=394198294229
export REELGPT_AZ=${REELGPT_AZ:-us-east-1d}
pull_light_exclude_args=
final_pull_timeout=45
case "${3:-modality}" in
  modality)
    worker_entry=infra/stage1/worker.sh
    export REELGPT_GUEST_MINUTES=27 REELGPT_FLEET_MINUTES=30
    work_minutes=24
    drain_minutes=26
    capacity_attempts=25
    ;;
  ami|ami-reversal)
    worker_entry=infra/ami/worker.sh
    export REELGPT_GUEST_MINUTES=36 REELGPT_FLEET_MINUTES=39
    work_minutes=33
    drain_minutes=35
    capacity_attempts=50
    ;;
  gemma)
    worker_entry=infra/gemma/worker.sh
    export REELGPT_GUEST_MINUTES=27 REELGPT_FLEET_MINUTES=30
    work_minutes=24
    drain_minutes=26
    capacity_attempts=50
    ;;
  gemma-e01|gemma-followup|gemma-e02-memory|gemma-open-video-stage-a)
    worker_entry=infra/gemma/worker.sh
    export REELGPT_GUEST_MINUTES=36 REELGPT_FLEET_MINUTES=39
    work_minutes=33
    drain_minutes=35
    capacity_attempts=50
    ;;
  gemma-open-video-stage-a-eval-resume)
    worker_entry=infra/gemma/worker.sh
    export REELGPT_GUEST_MINUTES=22 REELGPT_FLEET_MINUTES=24
    work_minutes=19
    drain_minutes=21
    capacity_attempts=50
    ;;
  gemma-open-video-stage-a1)
    worker_entry=infra/gemma/worker.sh
    # Independent deadlines: 56m worker budget measured from worker start, 60m drain,
    # 65m guest self-shutdown (starts on boot), and 85m absolute Fleet ValidUntil
    # (allows up to 20m pre-launch capacity search without consuming worker runtime).
    export REELGPT_GUEST_MINUTES=65 REELGPT_FLEET_MINUTES=85
    work_minutes=56
    drain_minutes=60
    capacity_attempts=90
    ;;
  gemma-open-video-stage-a2)
    worker_entry=infra/gemma/worker.sh
    # Independent deadlines: 54m worker budget measured from worker start, 58m drain,
    # 64m guest self-shutdown (starts on boot), and 84m absolute Fleet ValidUntil
    # (allows up to 20m pre-launch capacity search without consuming worker runtime).
    export REELGPT_GUEST_MINUTES=64 REELGPT_FLEET_MINUTES=84
    work_minutes=54
    drain_minutes=58
    capacity_attempts=90
    ;;
  gemma-open-video-stage-b1)
    worker_entry=infra/gemma/worker.sh
    # Independent deadlines: 85m worker budget measured from worker start, 105m drain
    # (20m headroom for incremental per-checkpoint transfer), 112m guest self-shutdown
    # (starts on boot), and 132m absolute Fleet ValidUntil (20m capacity search).
    export REELGPT_GUEST_MINUTES=112 REELGPT_FLEET_MINUTES=132
    work_minutes=85
    drain_minutes=105
    capacity_attempts=90
    pull_light_exclude_args="--exclude='*.safetensors' --exclude='*.pt'"
    final_pull_timeout=240
    ;;
  gemma-open-video-stage-b1-recover)
    worker_entry=infra/gemma/worker.sh
    # Independent deadlines: 38m worker budget measured from worker start, 62m drain
    # (24m headroom for incremental per-checkpoint transfer), 68m guest self-shutdown,
    # and 88m absolute Fleet ValidUntil (20m capacity search).
    export REELGPT_GUEST_MINUTES=68 REELGPT_FLEET_MINUTES=88
    work_minutes=38
    drain_minutes=62
    capacity_attempts=90
    pull_light_exclude_args="--exclude='*.safetensors' --exclude='*.pt'"
    final_pull_timeout=240
    ;;
  gemma-open-video-stage-b2-short)
    worker_entry=infra/gemma/worker.sh
    # Stage B.2 Workers 1 & 4 (B5b trajectories + base MT / Gate 1):
    # 92m worker budget, 112m drain (20m headroom for ~280-430 MiB checkpoint pull),
    # 118m guest self-shutdown, 138m absolute Fleet ValidUntil (20m capacity search).
    export REELGPT_GUEST_MINUTES=118 REELGPT_FLEET_MINUTES=138
    work_minutes=92
    drain_minutes=112
    capacity_attempts=90
    pull_light_exclude_args="--exclude='*.safetensors' --exclude='*.pt'"
    final_pull_timeout=240
    ;;
  gemma-open-video-stage-b2-long)
    worker_entry=infra/gemma/worker.sh
    # Stage B.2 Workers 2 & 3 (6 fast-arm trajectories + 12 MT + 8-10 1T evals):
    # 114m worker budget, 132m drain (18m headroom for checkpoint pull),
    # 138m guest self-shutdown, 158m absolute Fleet ValidUntil (20m capacity search).
    export REELGPT_GUEST_MINUTES=138 REELGPT_FLEET_MINUTES=158
    work_minutes=114
    drain_minutes=132
    capacity_attempts=90
    pull_light_exclude_args="--exclude='*.safetensors' --exclude='*.pt'"
    final_pull_timeout=240
    ;;
  *)
    echo 'Usage: run-fleet.sh PAYLOAD NEW_PRIVATE_RUN_DIRECTORY [modality|ami|ami-reversal|gemma|gemma-e01|gemma-followup|gemma-e02-memory|gemma-open-video-stage-a|gemma-open-video-stage-a-eval-resume|gemma-open-video-stage-a1|gemma-open-video-stage-a2|gemma-open-video-stage-b1|gemma-open-video-stage-b1-recover|gemma-open-video-stage-b2-short|gemma-open-video-stage-b2-long]' >&2
    exit 2
    ;;
esac
root=$(cd "$(dirname "$0")/../.." && pwd)
artifact_mode=none
if [[ ${3:-modality} == gemma* ]]; then
  artifact_mode=private-ssh
fi
if [[ ${3:-modality} == ami-reversal ]]; then
  artifact_mode=${REELGPT_ARTIFACT_MODE:-s3}
  case "$artifact_mode" in
    s3) "$root/infra/ami-reversal/archive.sh" verify ;;
    private-ssh) ;;
    *) echo 'Invalid AMI reversal artifact mode.' >&2; exit 2 ;;
  esac
fi
payload=$(realpath "${1:?Usage: run-fleet.sh MASKED_PAYLOAD NEW_PRIVATE_RUN_DIRECTORY}")
run=$(realpath -m "${2:?Provide a new private run directory}")
[[ $run != "$payload" ]]
mkdir -m 700 "$run"
export REELGPT_WORK_DIR=$run
cd "$run"
test -s "$payload/manifest.json"
revision=$(git -C "$root" rev-parse HEAD)
printf '%s\n' "$revision" > source-revision
git -C "$root" archive --format=tar.gz --output="$run/source.tar.gz" "$revision" -- \
  Dockerfile .dockerignore pyproject.toml uv.lock reelgpt experiments infra
tar -czf payload.tar.gz -C "$payload" .
tar -xOf source.tar.gz "$worker_entry" > worker.sh
sha256sum source.tar.gz source-revision payload.tar.gz worker.sh > bundle.sha256
ssh-keygen -q -t ed25519 -N '' -f worker-key

cleanup() {
  local status=$?
  trap - EXIT
  if [[ -s tag ]]; then
    date -uIseconds > cleanup-start.txt
    if "$root/infra/phase2/cleanup.sh"; then
      unlink worker-key
    else
      echo 'AWS cleanup requires verification.' >&2
      status=1
    fi
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"$root/infra/phase2/prepare.sh"

host=
for (( attempt=1; attempt<=capacity_attempts; attempt++ )); do
  if host=$(aws ec2 describe-fleet-instances --fleet-id "$(cat fleet)" --query 'ActiveInstances[0].InstanceId' --output text); then
    [[ $host != i-* ]] || break
  fi
  sleep 5
done
[[ $host == i-* ]]
printf '%s\n' "$host" > instance
aws ec2 wait instance-running --instance-ids "$host"
date -uIseconds > first-running-observed.txt
aws ec2 describe-instances --instance-ids "$host" \
  --query 'Reservations[0].Instances[0].{state:State.Name,launch:LaunchTime,az:Placement.AvailabilityZone,type:InstanceType,ami:ImageId,ip:PublicIpAddress}' \
  --output json > instance-binding.json
jq -e -r '.ip | select(type == "string")' instance-binding.json > ip
jq -e -r '.launch | select(type == "string")' instance-binding.json > launch-time.txt
jq 'del(.ip)' instance-binding.json > instance-shape.json
for attempt in {1..40}; do
  aws ec2 get-console-output --instance-id "$host" --latest --query Output --output text > console.log || true
  if ! grep -q REELGPT-GPU-BOOTSTRAP-OK console.log; then
    base64 -d console.log > console-decoded.log 2>/dev/null || true
    if grep -q REELGPT-GPU-BOOTSTRAP-OK console-decoded.log; then mv console-decoded.log console.log; fi
  fi
  if grep -q REELGPT-GPU-BOOTSTRAP-OK console.log; then
    awk -v ip="$(cat ip)" '$1=="REELGPT-HOST-ED25519" && $2=="ssh-ed25519" {print ip, $2, $3; exit}' console.log > known_hosts
    [[ ! -s known_hosts ]] || break
  fi
  sleep 5
done
test -s known_hosts
remote="ec2-user@$(cat ip)"
ssh_opts=(-F /dev/null -o UserKnownHostsFile=./known_hosts -o StrictHostKeyChecking=yes -o IdentitiesOnly=yes
          -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 -i worker-key)
selector=${3:-modality}
ssh_sg_rule_id=
current_ssh_cidr=
sync_ssh_ingress() {
  [[ $selector == gemma-* ]] || return 2
  local source_ip ingress rule old_cidr
  source_ip=$(curl -fsSL --max-time 10 https://checkip.amazonaws.com 2>/dev/null) || return 1
  [[ $source_ip =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || return 1
  if [[ -z $ssh_sg_rule_id ]]; then
    ingress=$(aws ec2 describe-security-group-rules --filters "Name=group-id,Values=$(cat group)" \
      --query 'SecurityGroupRules[?IsEgress==`false` && IpProtocol==`tcp` && FromPort==`22` && ToPort==`22`].[SecurityGroupRuleId,CidrIpv4]' \
      --output text) || return 1
    [[ $ingress != *$'\n'* ]] || return 1
    read -r rule old_cidr <<< "$ingress"
    [[ $rule == sgr-* && $old_cidr == */32 ]] || return 1
    ssh_sg_rule_id=$rule
    current_ssh_cidr=$old_cidr
  fi
  if [[ $current_ssh_cidr != "$source_ip/32" ]]; then
    jq -n --arg rule "$ssh_sg_rule_id" --arg cidr "$source_ip/32" \
      '[{SecurityGroupRuleId:$rule,SecurityGroupRule:{IpProtocol:"tcp",FromPort:22,ToPort:22,CidrIpv4:$cidr}}]' > ssh-ingress-update.json
    aws ec2 modify-security-group-rules --group-id "$(cat group)" \
      --security-group-rules file://ssh-ingress-update.json >/dev/null || return 1
    echo "[$(date -uIseconds)] Updated SSH ingress rule ($ssh_sg_rule_id): $current_ssh_cidr -> $source_ip/32" >&2
    current_ssh_cidr="$source_ip/32"
    return 0
  fi
  return 2
}
if [[ $selector == gemma-* ]]; then
  rc=0
  sync_ssh_ingress || rc=$?
  (( rc == 0 || rc == 2 ))
fi
ssh "${ssh_opts[@]}" "$remote" 'umask 077; mkdir reelgpt-stage1; nvidia-smi -L; systemctl is-active reelgpt-guest-deadline.timer'
scp "${ssh_opts[@]}" source.tar.gz source-revision payload.tar.gz bundle.sha256 worker.sh "$remote:reelgpt-stage1/"
request=$(date -d "$(cat request-time.txt)" +%s)
launch=$(date -d "$(cat launch-time.txt)" +%s)
worker_start=$(date +%s)
fleet_deadline=$((request + REELGPT_FLEET_MINUTES*60))
guest_deadline=$((launch + REELGPT_GUEST_MINUTES*60))
hard_cap=$(( (fleet_deadline < guest_deadline ? fleet_deadline : guest_deadline) - 180 ))
worker_deadline=$((worker_start + work_minutes*60))
if (( worker_deadline > hard_cap )); then
  worker_deadline=$hard_cap
fi
seconds=$((worker_deadline - worker_start))
(( seconds > 0 ))
drain_deadline=$((worker_deadline + (drain_minutes - work_minutes)*60))
if (( drain_deadline > hard_cap + 120 )); then
  drain_deadline=$((hard_cap + 120))
fi
ssh "${ssh_opts[@]}" "$remote" "cd reelgpt-stage1; umask 077; nohup bash -c '
  timeout --kill-after=10s ${seconds}s bash worker.sh > worker.log 2>&1
  status=\$?
  printf \"%s\\n\" \"\$status\" > status.tmp
  mv status.tmp status
' </dev/null >/dev/null 2>&1 &"

mkdir -m 700 collected
printf '%s\n' "$artifact_mode" > artifact-mode.txt
pull() {
  local mode=${1:-light}
  local file pull_secs remote_cmd dir
  local -a dirs
  if [[ $mode == final && -n $pull_light_exclude_args ]]; then
    # 1. Always secure all JSON/log/metadata files first (fast, <10s).
    pull light || pull light
    # 2. Load checkpoint directories into an array first and always pass ssh -n so
    #    SSH never consumes loop stdin; stream each checkpoint dir independently.
    mapfile -t dirs < <(ssh -n "${ssh_opts[@]}" "$remote" \
      "cd reelgpt-stage1 && find results -maxdepth 3 -type d \( -name 'step-*' -o -name 'smoke-checkpoint-*' \) | sort")
    for dir in "${dirs[@]}"; do
      [[ -n $dir ]] || continue
      echo "[$(date -uIseconds)] Pulling checkpoint dir: $dir"
      if ! (timeout "${final_pull_timeout}s" ssh -n "${ssh_opts[@]}" "$remote" \
              "cd reelgpt-stage1 && tar -cf - '$dir'" | tar -xf - -C collected); then
        echo "[$(date -uIseconds)] Retrying checkpoint dir: $dir"
        sync_ssh_ingress || true
        timeout "${final_pull_timeout}s" ssh -n "${ssh_opts[@]}" "$remote" \
          "cd reelgpt-stage1 && tar -cf - '$dir'" | tar -xf - -C collected
      fi
    done
    return 0
  fi
  file=$(mktemp)
  if [[ $mode == final ]]; then
    pull_secs=$final_pull_timeout
    remote_cmd='cd reelgpt-stage1; tar --ignore-failed-read -czf - worker.log results'
  else
    pull_secs=45
    remote_cmd="cd reelgpt-stage1; tar --ignore-failed-read ${pull_light_exclude_args} -czf - worker.log results"
  fi
  if timeout "${pull_secs}s" ssh -n "${ssh_opts[@]}" "$remote" "$remote_cmd" > "$file"; then
    tar -xzf "$file" -C collected
    rm -f "$file"
    return 0
  fi
  rm -f "$file"
  return 1
}
archive_result() {
  local phase=$1
  shift
  [[ $artifact_mode == s3 ]] || return 0
  local bundle="artifact-$phase.tar.gz"
  tar -czf "$bundle" -C collected "$@"
  timeout 100s "$root/infra/ami-reversal/archive.sh" \
    "$(cat tag)-$phase.tar.gz" "$bundle" "s3-$phase.tar.gz" > "s3-$phase-receipt.json"
}
while (( $(date +%s) < drain_deadline )); do
  ssh_rc=0
  status=$(ssh "${ssh_opts[@]}" "$remote" 'cat reelgpt-stage1/status 2>/dev/null') || ssh_rc=$?
  if (( ssh_rc == 255 )); then
    if sync_ssh_ingress; then
      ssh_rc=0
      status=$(ssh "${ssh_opts[@]}" "$remote" 'cat reelgpt-stage1/status 2>/dev/null') || ssh_rc=$?
    fi
  fi
  if (( ssh_rc == 0 )); then
    ssh "${ssh_opts[@]}" "$remote" \
      'cd reelgpt-stage1 && find results -type f -print0 | sort -z | xargs -0 -r sha256sum' > collected/output.sha256
    pull final || { sync_ssh_ingress || true; pull final; }
    (cd collected && sha256sum --check output.sha256 > verification.log)
    archive_result "status-$status" results worker.log output.sha256 verification.log
    cat collected/worker.log
    exit "$status"
  fi
  if ! pull light; then
    if sync_ssh_ingress; then
      pull light || true
    fi
  fi
  if [[ $artifact_mode == s3 ]]; then
    for seed in 42 43; do
      if [[ -s collected/results/seed-$seed-verified.json && ! -s s3-seed-$seed-receipt.json ]]; then
        archive_result "seed-$seed" "results/seed-$seed" "results/seed-$seed-verified.json"
      fi
    done
  fi
  echo "[$(date -uIseconds)] Worker active. $(tail -n 1 collected/worker.log 2>/dev/null || true)"
  sleep 20
done
pull final || true
echo 'Local time limit elapsed before complete output verification.' >&2
exit 124
