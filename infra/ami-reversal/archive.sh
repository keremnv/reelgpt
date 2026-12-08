#!/usr/bin/env bash
set -euo pipefail
umask 077
export AWS_PROFILE=reelgpt-alt AWS_DEFAULT_REGION=us-east-1 AWS_PAGER=""
bucket=${REELGPT_ARTIFACT_BUCKET:?Set the approved private Golden Hour Code S3 bucket}
prefix=${REELGPT_ARTIFACT_PREFIX:?Set the approved artifact prefix}
account=394198294229
[[ $prefix =~ ^[a-zA-Z0-9][-a-zA-Z0-9_/]*$ ]]
[[ $(aws sts get-caller-identity --query Account --output text) == "$account" ]]
s3() { aws s3api "$@" --bucket "$bucket" --expected-bucket-owner "$account"; }
if [[ ${1:-verify} == verify ]]; then
  s3 head-bucket
  s3 get-public-access-block | jq -e '[.PublicAccessBlockConfiguration[]] | length == 4 and all' >/dev/null
  [[ $(s3 get-bucket-location --query LocationConstraint --output text) == None ]]
  [[ $(s3 get-bucket-ownership-controls --query 'OwnershipControls.Rules[0].ObjectOwnership' --output text) == BucketOwnerEnforced ]]
  [[ $(s3 get-bucket-encryption --query 'ServerSideEncryptionConfiguration.Rules[0].ApplyServerSideEncryptionByDefault.SSEAlgorithm' --output text) == AES256 ]]
  exit
fi
phase=${1:?Provide a new object name}
file=${2:?Provide the archive file}
retrieved=${3:?Provide a private destination for the verified download}
[[ $phase =~ ^[a-zA-Z0-9][-a-zA-Z0-9_.]*$ ]]
[[ ! -e $retrieved && -s $file ]]
key="${prefix%/}/$phase"
checksum=$(openssl dgst -sha256 -binary "$file" | base64 -w0)
uploaded=$(s3 put-object --key "$key" --body "$file" --server-side-encryption AES256 \
  --checksum-sha256 "$checksum" --if-none-match '*')
[[ $(jq -r '.ChecksumSHA256' <<< "$uploaded") == "$checksum" ]]
version=$(jq -r '.VersionId // empty' <<< "$uploaded")
version_args=()
[[ -z $version ]] || version_args+=(--version-id "$version")
downloaded=$(s3 get-object --key "$key" --checksum-mode ENABLED "${version_args[@]}" "$retrieved")
[[ $(jq -r '.ChecksumSHA256' <<< "$downloaded") == "$checksum" ]]
cmp "$file" "$retrieved"
jq -n --arg bucket "$bucket" --arg key "$key" --arg version "$version" --arg checksum "$checksum" \
  --argjson bytes "$(stat -c %s "$file")" '{bucket:$bucket,key:$key,version_id:$version,sha256_base64:$checksum,bytes:$bytes}'
