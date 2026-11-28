#!/usr/bin/env bash
set -euo pipefail
: "${AWS_REGION:?Set AWS_REGION to the deployed worker region}"
if [[ $# != 4 ]]; then
    echo "Usage: $0 BUCKET QUEUE JOB_DEFINITION GPU_HOURLY_USD" >&2
    exit 2
fi
bucket=$1
queue=$2
definition=$3
rate=$4
export AWS_DEFAULT_REGION=$AWS_REGION AWS_PAGER=""
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
jq --argjson rate "$rate" -e '
    if ($rate | type) != "number" or $rate <= 0 then error("Provide a positive on-demand rate") else
    .hardware = {"device": "cuda", "hourly_usd": $rate} end
' "$root/fixtures/smoke.json" > "$scratch/experiment.json"
cp "$root/fixtures/"{tokens,probes}.json "$scratch/"
cd "$scratch"
sha256sum experiment.json tokens.json probes.json > SHA256SUMS
bundle=$(sha256sum SHA256SUMS | cut -d' ' -f1)
for file in experiment.json tokens.json probes.json SHA256SUMS; do
    aws s3 cp "$file" "s3://$bucket/bundles/$bundle/$file" --only-show-errors
done
aws batch submit-job --job-name reelgpt-smoke --job-queue "$queue" \
    --job-definition "$definition" --parameters "bundle=$bundle" --query jobId --output text
