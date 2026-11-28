#!/usr/bin/env bash
set -euo pipefail
: "${AWS_REGION:?Set AWS_REGION to the deployed worker region}"
if [[ $# != 4 || ( $3 != queue-only && $3 != launch ) ]]; then
    echo "Usage: $0 WORKER_STACK BUCKET queue-only|launch EC2_HOURLY_USD" >&2
    exit 2
fi
stack=$1 bucket=$2 mode=$3 rate=$4
export AWS_DEFAULT_REGION=$AWS_REGION AWS_PAGER=""
output() {
    aws cloudformation describe-stacks --stack-name "$stack" \
        --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue | [0]" --output text
}
compute=$(output Compute)
queue=$(output Queue)
definition=$(output JobDefinition)
group=$(output DeadlineGroup)
role=$(output DeadlineRole)
device=$(output Device)
[[ $(aws batch describe-compute-environments --compute-environments "$compute" \
     --query 'computeEnvironments[0].state' --output text) == DISABLED ]]
for state in SUBMITTED PENDING RUNNABLE STARTING RUNNING; do
    [[ $(aws batch list-jobs --job-queue "$queue" --job-status "$state" \
           --query 'length(jobSummaryList)' --output text) == 0 ]]
done

minutes=3
if [[ $mode == launch ]]; then
    quota_code=L-DB2E81BA
    if [[ $device == cpu ]]; then quota_code=L-1216C47A; fi
    quota=$(aws service-quotas get-service-quota --service-code ec2 --quota-code "$quota_code" \
        --query Quota.Value --output text)
    if ! jq -en --argjson quota "$quota" --argjson rate "$rate" '$quota >= 4 and $rate > 0 and (2 * ($rate + 0.02)) <= 10' >/dev/null; then
        echo "Launch is outside the confirmed EC2 quota or estimate allowance." >&2
        exit 1
    fi
    aws s3api put-object --bucket "$bucket" --key "phase0b/launch-guards/$stack" \
        --if-none-match '*' >/dev/null
    minutes=60
    if [[ $device == cpu ]]; then minutes=25; fi
fi
deadline=$(date -u -d "+$minutes minutes" +%Y-%m-%dT%H:%M:%S)
partition=$(cut -d: -f2 <<< "$role")
schedule() {
    local name=$1 action=$2 input=$3
    local target
    target=$(jq -n --arg arn "arn:$partition:scheduler:::aws-sdk:batch:$action" \
        --arg role "$role" --arg input "$input" \
        '{Arn:$arn,RoleArn:$role,Input:$input,RetryPolicy:{MaximumEventAgeInSeconds:300,MaximumRetryAttempts:3}}')
    aws scheduler create-schedule --name "$name" --group-name "$group" \
        --schedule-expression "at($deadline)" --schedule-expression-timezone UTC \
        --flexible-time-window Mode=OFF --action-after-completion DELETE --target "$target" >/dev/null
}

job=$(REELGPT_SMOKE_DEVICE="$device" infra/submit-smoke.sh "$bucket" "$queue" "$definition" "$rate" "$stack")
trap 'aws batch terminate-job --job-id "$job" --reason "Deadline setup failed" >/dev/null' ERR
schedule "cancel-$job" terminateJob \
    "$(jq -n --arg job "$job" '{JobId:$job,Reason:"ReelGPT independent cleanup deadline"}')"
if [[ $mode == launch ]]; then
    schedule disable-compute updateComputeEnvironment \
        "$(jq -n --arg compute "$compute" '{ComputeEnvironment:$compute,State:"DISABLED"}')"
    aws batch update-compute-environment --compute-environment "$compute" --state ENABLED >/dev/null
fi
trap - ERR
printf '%s\n' "$job"
printf 'Cleanup deadline UTC %s (%s)\n' "$deadline" "$mode" >&2
