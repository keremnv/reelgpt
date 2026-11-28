#!/usr/bin/env bash
set -euo pipefail
region=${1:?Usage: infra/preflight.sh REGION}
export AWS_PAGER=""
aws sts get-caller-identity --region "$region" --query 'length(Account)' --output text >/dev/null
aws service-quotas get-service-quota --region "$region" --service-code ec2 \
    --quota-code L-DB2E81BA --query 'Quota.[QuotaName,Value]' --output table
aws ec2 describe-instance-type-offerings --region "$region" --location-type availability-zone \
    --filters Name=instance-type,Values=g4dn.xlarge,g5.xlarge,g6.xlarge \
    --query 'InstanceTypeOfferings[].[InstanceType,Location]' --output table
for template in infra/storage.yml infra/worker.yml; do
    aws cloudformation validate-template --region "$region" --template-body "file://$template" \
        --query 'Description' --output text
done
