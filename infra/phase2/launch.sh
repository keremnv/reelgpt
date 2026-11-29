#!/usr/bin/env bash
set -euo pipefail
export AWS_PROFILE=reelgpt-alt AWS_DEFAULT_REGION=us-east-1 AWS_PAGER=""
cd "$(dirname "$0")"
rm -f instance ip known_hosts console.log console-decoded.log fleet-deletion.json deletion-time.txt termination-verified.txt cleanup-inventory.json
echo "[$(date -uIseconds)] prepare.sh"
bash ./prepare.sh
host=''
for attempt in {1..30}; do
  host=$(aws ec2 describe-fleet-instances --fleet-id "$(cat fleet)" --query 'ActiveInstances[0].InstanceId' --output text)
  [[ $host != i-* ]] || break
  sleep 10
done
[[ $host == i-* ]]
printf '%s\n' "$host" > instance
aws ec2 wait instance-running --instance-ids "$host"
aws ec2 describe-instances --instance-ids "$host" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text > ip
aws ec2 describe-instances --instance-ids "$host" --query 'Reservations[0].Instances[0].LaunchTime' --output text > launch-time.txt
echo "[$(date -uIseconds)] $host $(cat ip) launched $(cat launch-time.txt); waiting for bootstrap"
for attempt in {1..60}; do
  aws ec2 get-console-output --instance-id "$host" --latest --query Output --output text > console.log || true
  if grep -q 'REELGPT-HOST-ED25519 ssh-ed25519 ' console.log; then
    awk -v ip="$(cat ip)" '$1=="REELGPT-HOST-ED25519" && $2=="ssh-ed25519" { print ip, $2, $3; exit }' console.log > known_hosts
    [[ ! -s known_hosts ]] || break
  fi
  sleep 10
done
test -s known_hosts
remote="ec2-user@$(cat ip)"
ssh_opts=(-F /dev/null -o UserKnownHostsFile=./known_hosts -o StrictHostKeyChecking=yes -o IdentitiesOnly=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -i worker-key)
ssh "${ssh_opts[@]}" "$remote" 'mkdir -p reelgpt-phase2 && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && systemctl is-active reelgpt-guest-deadline.timer'
scp "${ssh_opts[@]}" code.tar.gz pt-corpus.tar.gz matrix-reference.json source-revision on-worker-setup.sh run-lanes.sh "$remote:reelgpt-phase2/"
echo "[$(date -uIseconds)] worker setup"
ssh "${ssh_opts[@]}" "$remote" 'cd reelgpt-phase2 && bash ./on-worker-setup.sh 2>&1 | tee setup.log'
echo "[$(date -uIseconds)] starting detached lanes"
ssh "${ssh_opts[@]}" "$remote" 'cd reelgpt-phase2 && sudo systemd-run --unit=reelgpt-lanes --uid=ec2-user --working-directory=/home/ec2-user/reelgpt-phase2 /bin/bash ./run-lanes.sh && sleep 5 && systemctl is-active reelgpt-lanes'
echo "[$(date -uIseconds)] LANES STARTED"
