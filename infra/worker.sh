#!/usr/bin/env bash
set -euo pipefail
bundle=${1:?Provide the SHA-256 of the bundle checklist}
shift
[[ $bundle =~ ^[a-f0-9]{64}$ ]]
: "${REELGPT_BUCKET:?}" "${AWS_BATCH_JOB_ID:?}"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
mkdir "$scratch/bundle"
cd "$scratch/bundle"
prefix="s3://$REELGPT_BUCKET/bundles/$bundle"
aws s3 cp "$prefix/SHA256SUMS" SHA256SUMS --only-show-errors
printf '%s  SHA256SUMS\n' "$bundle" | sha256sum -c -
inputs=()
while read -r checksum name; do
    [[ $checksum =~ ^[a-f0-9]{64}$ && $name =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]]
    aws s3 cp "$prefix/$name" "$name" --only-show-errors
    if [[ $name != experiment.json ]]; then inputs+=(--input "$scratch/bundle/$name"); fi
done < SHA256SUMS
sha256sum -c SHA256SUMS
cd /app
if [[ $# == 0 ]]; then set -- python -m reelgpt.smoke; fi
status=0
python -m reelgpt.run --root "$scratch" --id "$AWS_BATCH_JOB_ID" \
    --config "$scratch/bundle/experiment.json" "${inputs[@]}" -- "$@" || status=$?
destination="s3://$REELGPT_BUCKET/runs/$AWS_BATCH_JOB_ID"
run="$scratch/$AWS_BATCH_JOB_ID"
if [[ -f $run/result.json ]]; then
    aws s3 cp "$run/" "$destination/" --recursive --exclude result.json --only-show-errors
    aws s3 cp "$run/result.json" "$destination/result.json" --only-show-errors
fi
exit "$status"
