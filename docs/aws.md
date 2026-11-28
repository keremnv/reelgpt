# AWS research and runbook

## Design

One dedicated Batch queue can start a managed on-demand EC2 host when work arrives. Use the GPU configuration for training and the CPU configuration only to diagnose the cloud path when GPU quota is unavailable. The host is eligible to drain to zero when the queue is idle. Use an existing public subnet in an AZ that offers the chosen GPU, with public IPv4 auto-assignment and a route to an internet gateway. The security group has zero inbound rules and HTTPS egress. This avoids a NAT gateway charge. The local image and cloud job use the same locked workload. The remote worker verifies a content-addressed input bundle, writes results to a unique S3 prefix and publishes the final result marker after all artifacts upload.

```mermaid
flowchart LR
  Git["Git commit + uv.lock"] --> Build["Local Docker build"]
  Build --> ECR["Private ECR image digest"]
  Operator -->|stage input bytes and hashes| S3["Private versioned S3"]
  Operator -->|submit by bundle digest| Batch["Batch queue"]
  Batch --> GPU["One managed EC2 GPU host"]
  ECR -->|pull image| GPU
  S3 -->|read bundles| GPU
  GPU -->|write run artifacts| S3
  GPU --> Logs["CloudWatch Logs, 14 days"]
```

IAM separates host registration, image pull/logging, and the job's artifact permissions. The job role reads bundles and writes run outputs. S3 and ECR survive teardown of the worker and are retained on storage stack deletion. A 15-minute attempt timeout applies after the job starts running, with one attempt. Arm the independent deadline before enabling the compute environment for a smoke job. The deadline also covers queued and starting time. The bound limits normal experiment execution. Boot, pull and instance drain take additional time, and an interrupted job might only leave CloudWatch logs. [Batch GPU jobs](https://docs.aws.amazon.com/batch/latest/userguide/gpu-jobs.html) · [Allocation](https://docs.aws.amazon.com/batch/latest/userguide/allocation-strategies.html) · [Job lifecycle](https://docs.aws.amazon.com/batch/latest/userguide/job_states.html) · [Timeouts](https://docs.aws.amazon.com/batch/latest/userguide/job_timeouts.html)

An existing EC2 GPU can provide a quicker first CUDA check if its driver, Docker GPU runtime and VRAM are adequate. It requires manual lifecycle control and a separately authorised use of the host. Batch is the starting IaC experiment. SageMaker Training also has managed job lifecycles and adds another container contract and per-instance pricing. Spot is worth comparing after output recovery is verified. Ephemeral CPU is sufficient for the fixture or a small offline inference baseline. The experiment architecture does not require permanent GPU hosting.

## Public rates

Linux shared on-demand USD, 2026-11-28. Catalog entries indicate public regional offerings. Confirm AZ offerings, quota and live capacity separately.

| GPU worker | VRAM | London eu-west-2 | N. Virginia us-east-1 |
| --- | ---: | ---: | ---: |
| g4dn.xlarge, NVIDIA T4 | 16 GiB | 0.615/h | 0.526/h |
| g5.xlarge, NVIDIA A10G | 24 GiB | 1.277/h | 1.006/h |
| g6.xlarge, NVIDIA L4 | 24 GiB | 1.0216/h | 0.8048/h |

USD with a 40 GB gp3 disk and one public IPv4 address. A half hour of host lifetime is approximately USD 0.52 in London or 0.41 in Virginia on G6. Twenty such jobs plus 10 GB S3 Standard and an assumed 5 GB ECR image for a month are about USD 11.06 or 8.87 respectively, before taxes, log ingestion, requests, egress, and prior artifact versions. This uses USD 0.0928/0.08 per GB-month for gp3, USD 0.024/0.023 per GB-month for S3 Standard, ECR at USD 0.10/GB-month and IPv4 at USD 0.005/hour. Batch itself has no surcharge. Storage and retained versions accrue costs while compute is idle. Set an agreed monthly cap and billing alert before the first launch. Use EC2 runtime and billing line items for reconciliation. Workload timing excludes AWS startup/drain. Budget alerts can lag and do not impose a hard cap. [London EC2 catalog](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/eu-west-2/index.csv) · [Virginia EC2 catalog](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.csv) · [AWS Batch pricing](https://aws.amazon.com/batch/pricing/) · [S3 pricing](https://aws.amazon.com/s3/pricing/) · [ECR pricing](https://aws.amazon.com/ecr/pricing/) · [VPC pricing](https://aws.amazon.com/vpc/pricing/)

## Preflight and provisioning

From the repository root, with a signed-in profile and selected region, run the read-only checks.

```bash
export AWS_REGION=eu-west-2
export AWS_DEFAULT_REGION="$AWS_REGION"
infra/preflight.sh "$AWS_REGION"
```

G/VT on-demand quota must allow at least four free vCPUs for one additional host. Confirm any current G/VT usage in-region. Pick an offered GPU AZ with an existing suitable subnet. Confirm the deployment principal can create the CloudFormation stack, pass the required workload and Scheduler role ARNs and create service-linked roles if absent. Use `aws cloudformation deploy --no-execute-changeset` if previewing before authorised deployment. Preflight template validation checks parsing. Change-set validation checks the proposed resources and parameters against the target account.

After budget authorisation, provision storage and fetch its outputs.

```bash
aws cloudformation deploy --stack-name reelgpt-storage --template-file infra/storage.yml
output() {
  aws cloudformation describe-stacks --stack-name "$1" \
    --query "Stacks[0].Outputs[?OutputKey=='$2'].OutputValue | [0]" --output text
}
bucket=$(output reelgpt-storage Bucket)
registry=$(output reelgpt-storage Registry)
repository=$(output reelgpt-storage Repository)
revision=$(git rev-parse HEAD)
aws ecr get-login-password | docker login --username AWS --password-stdin "${registry%%/*}"
docker build --platform linux/amd64 --build-arg SOURCE_REVISION="$revision" -t "$registry:$revision" .
docker push "$registry:$revision"
digest=$(aws ecr describe-images --repository-name "$repository" --image-ids imageTag="$revision" \
  --query 'imageDetails[0].imageDigest' --output text)
```

Set `vpc_id` and the comma-delimited `public_subnets` from the selected account and AZs. Deploy the worker, submit one synthetic job, and watch the state and logs.

```bash
aws cloudformation deploy --stack-name reelgpt-worker --template-file infra/worker.yml \
  --capabilities CAPABILITY_IAM --parameter-overrides Vpc="$vpc_id" \
  PublicSubnets="$public_subnets" ArtifactBucket="$bucket" ImageRepository="$repository" \
  ImageDigest="$digest" InstanceType=g6.xlarge
compute=$(output reelgpt-worker Compute)
aws batch update-compute-environment --compute-environment "$compute" --state DISABLED
aws batch describe-compute-environments --compute-environments "$compute" \
  --query 'computeEnvironments[0].[state,status]'
# Wait for DISABLED and VALID before continuing.
job=$(infra/guarded-smoke.sh reelgpt-worker "$bucket" launch 1.0216)
aws batch describe-jobs --jobs "$job" --query 'jobs[0].[status,statusReason,container.logStreamName]'
aws logs tail "$(output reelgpt-worker Logs)" --since 15m
aws s3 cp "s3://$bucket/runs/$job/" "runs/$job/" --recursive
```

Batch requires an enabled environment at creation. Deploy the stack with an empty dedicated queue, then disable the environment before staging any job. The guard rejects active work, checks quota, and uses an S3 conditional write to permit one launch per stack name and bucket. It schedules a job deadline and deactivation independently before enabling service. Worker tags include the stack name. Use queue-only mode to test the deadline while provisioning remains disabled. Adjust the rate to match region and selected instance. The optional c6i.xlarge diagnostic uses 25 minutes and the Standard quota. The G-series guard uses 60 minutes, retaining time for retries and draining within the Phase 0B two-hour allowance. Settle any launch-guard objects explicitly before reusing a stack name. [Batch compute state](https://docs.aws.amazon.com/batch/latest/APIReference/API_ComputeEnvironmentDetail.html) · [Scheduler targets](https://docs.aws.amazon.com/scheduler/latest/UserGuide/managing-targets-universal.html) If the queue stalls or a job exceeds the intended lifecycle, use `aws batch terminate-job --job-id "$job" --reason 'Phase 0 smoke window ended'`. Check the job is terminal and confirm no remaining ReelGPT EC2 hosts after drain. Delete the worker stack when done. The storage stack can stay for subsequent experiments.

```bash
aws cloudformation delete-stack --stack-name reelgpt-worker
aws cloudformation wait stack-delete-complete --stack-name reelgpt-worker
```

If stack deletion reports an enabled compute environment, use `aws cloudformation describe-stack-resource` to look up the physical IDs of `Queue` and `Compute`. Disable the queue and compute environment with `aws batch update-job-queue --job-queue "$queue" --state DISABLED` and `aws batch update-compute-environment --compute-environment "$compute" --state DISABLED`. Let CloudFormation remove the queue and its association, then retry stack deletion. Verify the queue is drained before doing this. [Batch deletion prerequisites](https://docs.aws.amazon.com/batch/latest/APIReference/API_DeleteComputeEnvironment.html)

For full teardown, export needed artifacts, delete the storage stack, then explicitly delete the retained registry and versioned bucket if authorised. The bucket must be emptied of all object versions and delete markers and the registry of all images. Preserve names from the storage stack outputs before deleting it. Retained resources still accrue normal storage charges.
