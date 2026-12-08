# Stage 1 · AWS preflight

8 December 2026, approximately 10:08 UTC · Golden Hour Code · `reelgpt-alt` · `us-east-1` · [Costed execution plan](stage1-aws-execution.md)

**Golden Hour Code has eight unused on-demand G/VT vCPUs.** One `g6.xlarge` needs four vCPUs. Direct EC2 Fleet is the proposed route, subject to execution approval and launch-time capacity. The Organization's service control policy denies Batch, CloudFormation and private ECR reads. The existing Phase 2 direct EC2 procedure is the relevant starting point. [Direct G6 procedure](phase0b.md#direct-g6-follow-up-in-the-alternate-account)

## Golden Hour Code, live read-only results

| Check | Observation |
|---|---|
| Identity | STS confirmed AWS account **394198294229** via `reelgpt-alt`, assumed role `AccountFullAccessRole`, after refreshing the local login session. |
| On-demand G/VT | Applied **8**, with zero current EC2 instances in pending, running, stopping, stopped or shutting-down state. The returned eight-vCPU request, case `179567961700453`, is `CASE_CLOSED` as of 26 November 2026. No open request was returned. |
| Spot G/VT | Applied **0**, with no returned requests. |
| Reservations and cleanup inventory | Zero active/pending/scheduled/assessing/delayed Capacity Reservations, active/payment-pending Reserved Instances, active/submitted/modifying/deleted-running fleets or ReelGPT-tagged EBS volumes. |
| Standard G6 offerings | `g6.xlarge`, `g6.2xlarge`, `g6.4xlarge`, `g6.8xlarge`, `g6.12xlarge`, `g6.16xlarge`, `g6.24xlarge` and `g6.48xlarge` are offered in **us-east-1a, 1b, 1c, 1d and 1f**. No standard G6 offering in 1e. |
| G6 variants | The returned G6e xlarge through 48xlarge sizes and G6f large through 4xlarge sizes are offered in 1a, 1b, 1c and 1d. |
| EC2 prerequisites | The default VPC has available public-IP subnets with active internet gateway routing. The Phase 2 GPU AMI `ami-0b8f7c7154f9e8f8b` is available, Amazon-owned and x86_64. The `AWSServiceRoleForEC2Fleet` role exists. Prefer **us-east-1d** as the initial AZ based on the previous successful launch there and the current offering. Actual capacity and authorization for a new launch were not tested. |
| Batch, CloudFormation and private ECR | Describe calls returned explicit service control policy denies. The inventories are inaccessible through these calls. The managed worker deployed in the other account is outside this route. |
| S3 | Resource Groups Tagging returned no S3 bucket ARN in `us-east-1`. Untagged buckets and objects were outside this inventory. Use local staging and retrieval across the approved EC2 connection for this plan. |

## Original account, separate earlier check

The data below concern `reelgpt-gpu` (account 276663280044) around 10:00 UTC. Its G/VT quota is zero and its retained Batch environment is idle. The named S3 and ECR resources belong to that account.

| Check | Observation |
|---|---|
| Identity | STS confirmed AWS account **276663280044**, assumed role `AccountFullAccessRole`, under the `reelgpt-gpu` profile. |
| On-demand G/VT | `L-DB2E81BA`, applied **0**. The sole returned request sought **4** and was `CASE_CLOSED`, last updated **04:49:41 UTC on 8 December 2026**, case `179582712100298`. There is no outstanding request in the returned history. The record does not give a closure reason. |
| Spot G/VT | `L-3819A6DF`, applied **0**, no returned requests. |
| EC2 usage | Zero regional instances in pending, running, stopping, stopped or shutting-down state. Zero active/pending/scheduled/assessing/delayed Capacity Reservations, active/payment-pending Reserved Instances, active/submitted/modifying/deleted-running fleets or EBS volumes tagged `Project=ReelGPT`. |
| Standard G6 offerings | `g6.xlarge`, `g6.2xlarge`, `g6.4xlarge`, `g6.8xlarge`, `g6.12xlarge`, `g6.16xlarge`, `g6.24xlarge` and `g6.48xlarge` are each offered in **us-east-1a, 1b, 1c, 1d and 1f** for this account. No standard G6 offering was returned in 1e. Offerings do not establish actual launch capacity. |
| G6 variants | The returned G6e xlarge through 48xlarge sizes and G6f large, xlarge, 2xlarge and 4xlarge sizes are offered in 1a/1b/1c/1d. These were outside the sizing proposal. |
| CloudFormation | Both `reelgpt-phase0b-storage` and `reelgpt-phase0b-worker` are `CREATE_COMPLETE`. The live stack templates match the local storage and worker templates apart from a trailing blank line returned by the CLI. The deployed worker's template summary requires `CAPABILITY_IAM`. |
| Batch | Environment `Compute-xRnJJNLKAFCXIcCM` is **DISABLED / VALID**, health reason `ComputeEnvironment Healthy`; min/desired/max **0/0/4**. Managed on-demand `g6.xlarge` with `ECS_AL2023_NVIDIA`. Queue `Queue-lDQOBwrcgoMAutfW` is **ENABLED / VALID** and has zero jobs across all five preterminal states. Active definition `Job-dx7Sd1Ih5clOkzsk:1` requests one GPU, two vCPUs, 8,192 MiB and a 900-second running timeout. The dedicated Scheduler group exists with zero schedules. |
| Worker network | The single configured subnet is in **us-east-1c** (`use1-az4`), is available, auto-assigns public IPv4 and had 4,091 free private IPs. Its VPC uses the main route table with an active default route to an internet gateway. The worker SG has no inbound rules and TCP/443 egress. Other offered AZs require separately validating and approving their launch subnets. |
| S3 | CloudFormation and resource-tag inventory both identify `reelgpt-phase0b-storage-artifacts-v4tzojuuqsfk`. The deployed template declares SSE-S3, public-access blocks, versioning and TLS-only access. Current content, version counts, settings drift and actual billed storage were outside this metadata-only check. |
| ECR | One immutable repository `reelgpt-phase0b-storage-images-ypmpi5h1lt6w`, with one **3,142,019,802-byte** image. Digest `sha256:44a3778358149a291fcdda4dbfea1e249658bda10b48d6b8350bbe2f52798d97` matches the active Batch definition. The image is the retained smoke workload, tagged by its source revision. |

EC2, Service Quotas, CloudFormation, Batch, Scheduler, Resource Groups Tagging, ECR and Pricing checks used read-only API calls. S3 existence used stack and tagging metadata, and cost estimates used public list rates. Validation used the local repo's `cfn-lint` and the existing stack summary. Local lint passed for both templates in Virginia. A separate cfn-guard rule run was unavailable. A new deployment/change-set validation, IAM authorization for proposed changes and actual GPU placement are unverified. The deployed worker uses the existing smoke image and bundle contract. The proposed research jobs require the packaging and recovery changes outlined in the execution plan.

## Current price anchors

The AWS Pricing API returned Linux/shared/on-demand EC2 rates of **USD 0.8048/h** for `g6.xlarge` (SKU `TPKUC6XYSUQ3VFK2`) and **USD 0.9776/h** for `g6.2xlarge` (SKU `XCA3J9EEM739PU6M`). The latter requires eight vCPUs and is outside the worker's allowed types. Adding 40 GiB gp3 and one public IPv4 brings the selected host to about **USD 0.814/h** before other charges. The retained ECR image implies about **USD 0.31/month** in registry storage at public rates. This is an estimate of that image alone. [AWS EC2 price catalog](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.csv) · [EBS pricing](https://aws.amazon.com/ebs/pricing/) · [VPC pricing](https://aws.amazon.com/vpc/pricing/) · [ECR pricing](https://aws.amazon.com/ecr/pricing/)

## Relevant commands

Use `--profile reelgpt-alt --region us-east-1` for the Golden Hour Code checks. Use `reelgpt-gpu` only when repeating the separate original-account inventory. Use STS `get-caller-identity`; Service Quotas `get-service-quota` and `list-requested-service-quota-change-history-by-quota`; EC2 `describe-instance-type-offerings`, `describe-instances`, `describe-capacity-reservations`, `describe-reserved-instances`, `describe-subnets` and `describe-route-tables`; CloudFormation `describe-stacks`, `list-stack-resources`, `get-template` and `get-template-summary` for the two named stacks; Batch `describe-compute-environments`, `describe-job-queues`, `describe-job-definitions` and `list-jobs`; ECR `describe-repositories` and `describe-images`. Repeat using the intended profile near any authorized execution window. [EC2 offerings](https://docs.aws.amazon.com/cli/latest/reference/ec2/describe-instance-type-offerings.html) · [Batch compute state](https://docs.aws.amazon.com/batch/latest/APIReference/API_ComputeEnvironmentDetail.html)
