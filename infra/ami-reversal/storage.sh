#!/usr/bin/env bash
set -euo pipefail
umask 077
export AWS_PROFILE=reelgpt-alt AWS_DEFAULT_REGION=us-east-1 AWS_PAGER=""
account=394198294229
bucket=reelgpt-research-394198294229-us-east-1-an
[[ $(aws sts get-caller-identity --query Account --output text) == "$account" ]]
s3() { aws s3api "$@" --bucket "$bucket" --expected-bucket-owner "$account"; }
if [[ ${1:-verify} == create ]]; then
  if s3 head-bucket > /dev/null 2>&1; then
    echo 'Bucket already exists. Use verify mode for the existing configuration.' >&2
    exit 1
  fi
  aws s3api create-bucket --bucket "$bucket" --bucket-namespace account-regional >/dev/null
  s3 put-bucket-versioning --versioning-configuration Status=Enabled
  s3 put-bucket-encryption --server-side-encryption-configuration \
    '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"},"BlockedEncryptionTypes":{"EncryptionType":["SSE-C"]}}]}'
  if policy=$(s3 get-bucket-policy --query Policy --output text 2>&1); then
    echo 'Unexpected existing policy on the new bucket.' >&2
    exit 1
  fi
  [[ $policy == *NoSuchBucketPolicy* ]]
  policy=$(jq -n --arg arn "arn:aws:s3:::$bucket" '{
    Version:"2012-10-17",Statement:[{Sid:"RequireTLS",Effect:"Deny",Principal:"*",Action:"s3:*",
      Resource:[$arn,($arn+"/*")],Condition:{Bool:{"aws:SecureTransport":"false"}}}]}')
  s3 put-bucket-policy --policy "$policy"
fi
[[ $(s3 get-bucket-location --query LocationConstraint --output text) == None ]]
s3 get-public-access-block | jq -e '[.PublicAccessBlockConfiguration[]] | length == 4 and all' >/dev/null
[[ $(s3 get-bucket-policy-status --query PolicyStatus.IsPublic --output text) == False ]]
[[ $(s3 get-bucket-ownership-controls --query 'OwnershipControls.Rules[0].ObjectOwnership' --output text) == BucketOwnerEnforced ]]
[[ $(s3 get-bucket-versioning --query Status --output text) == Enabled ]]
[[ $(s3 get-bucket-encryption --query 'ServerSideEncryptionConfiguration.Rules[0].ApplyServerSideEncryptionByDefault.SSEAlgorithm' --output text) == AES256 ]]
s3 get-bucket-policy --query Policy --output text | jq -e \
  'any(.Statement[]; .Effect == "Deny" and .Condition.Bool["aws:SecureTransport"] == "false")' >/dev/null
printf '%s\n' "$bucket"
