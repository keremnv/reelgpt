#!/usr/bin/env bash
set -euo pipefail
export AWS_PROFILE=reelgpt-alt AWS_DEFAULT_REGION=us-east-1 AWS_PAGER=""
cd "${REELGPT_WORK_DIR:-$(dirname "$0")}"
[[ $(aws sts get-caller-identity --query Account --output text) == "${REELGPT_AWS_ACCOUNT:?set REELGPT_AWS_ACCOUNT}" ]]
run=$(cat tag)
[[ $run == reelgpt-phase2-* ]]
if [[ -s fleet ]]; then
  aws ec2 delete-fleets --fleet-ids "$(cat fleet)" --terminate-instances > fleet-deletion.json
  [[ $(jq '.UnsuccessfulFleetDeletions | length' fleet-deletion.json) == 0 ]]
  date -uIseconds > deletion-time.txt
fi
if [[ -s instance ]]; then
  host=$(cat instance)
  state=$(aws ec2 describe-instances --instance-ids "$host" --query 'Reservations[0].Instances[0].State.Name' --output text)
  if [[ $state != terminated && $state != shutting-down ]]; then
    aws ec2 terminate-instances --instance-ids "$host" > instance-termination.json
  fi
  aws ec2 wait instance-terminated --instance-ids "$host"
  date -uIseconds > termination-verified.txt
fi
if [[ -s launch-template ]]; then
  aws ec2 delete-launch-template --launch-template-id "$(cat launch-template)" >/dev/null
fi
aws ec2 delete-key-pair --key-name "$run" >/dev/null
if [[ -s group ]]; then
  deleted=0
  for attempt in {1..15}; do
    if aws ec2 delete-security-group --group-id "$(cat group)" > delete-group.log 2>&1; then
      deleted=1
      break
    fi
    sleep 5
  done
  [[ $deleted == 1 ]]
fi
active=$(aws ec2 describe-instances --filters "Name=tag:Run,Values=$run" Name=instance-state-name,Values=pending,running,shutting-down,stopping,stopped --query 'length(Reservations[].Instances[])' --output text)
any_active=$(aws ec2 describe-instances --filters Name=instance-state-name,Values=pending,running,shutting-down,stopping,stopped --query 'length(Reservations[].Instances[])' --output text)
volumes=$(aws ec2 describe-volumes --filters "Name=tag:Run,Values=$run" --query 'length(Volumes)' --output text)
keys=$(aws ec2 describe-key-pairs --filters "Name=tag:Run,Values=$run" --query 'length(KeyPairs)' --output text)
groups=$(aws ec2 describe-security-groups --filters "Name=tag:Run,Values=$run" --query 'length(SecurityGroups)' --output text)
templates=$(aws ec2 describe-launch-templates --filters "Name=tag:Run,Values=$run" --query 'length(LaunchTemplates)' --output text)
jq -n --argjson active "$active" --argjson any_active "$any_active" --argjson volumes "$volumes" --argjson keys "$keys" --argjson groups "$groups" --argjson templates "$templates" \
  '{active_hosts:$active,account_active_hosts:$any_active,volumes:$volumes,keys:$keys,groups:$groups,launch_templates:$templates}' > cleanup-inventory.json
cat cleanup-inventory.json
jq -e '[.[]] | all(. == 0)' cleanup-inventory.json >/dev/null
echo "OVERNIGHT AWS CLEANUP 100% VERIFIED ZERO RESOURCES!"
