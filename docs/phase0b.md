# Phase 0B operational research environment

Run from the repository root on Linux x86-64. The text and video environments have separate uv locks. All training and media observations here use generated fixtures.

## Pinned checkpoints and offline cache

```bash
uv sync --locked --extra cpu
mkdir -p .local/phase0b-cache runs
export HF_HUB_CACHE="$PWD/.local/phase0b-cache"
uv run --locked --extra cpu python -m reelgpt.cache Qwen/Qwen2.5-0.5B-Instruct \
  7ae557604adf67be50417f59c2c2f167def9a775 > runs/qwen-cache.json
uv run --locked --extra cpu python -m reelgpt.cache Qwen/Qwen3-VL-2B-Instruct \
  89644892e4d85e24eaac8bacfd4f463576704203 > runs/vl-cache.json
uv run --locked --extra cpu python -m reelgpt.cache openai/whisper-tiny.en \
  87c7102498dcde7456f24cfd30239ca606ed9063 > runs/whisper-cache.json
export HF_HUB_OFFLINE=1
uv run --locked --extra cpu python -m reelgpt.cache Qwen/Qwen2.5-0.5B-Instruct \
  7ae557604adf67be50417f59c2c2f167def9a775 --offline > runs/qwen-cache-warm.json
diff <(jq -S .snapshot_sha256 runs/qwen-cache.json) <(jq -S .snapshot_sha256 runs/qwen-cache-warm.json)
```

The command fetches safetensors and model/tokenizer assets at a full revision, checks shard indices, and records per-file SHA-256. Keep the cache out of Git. A fresh worker can use the public downloads on its encrypted root disk. An explicitly mounted cache can be shared between jobs on the same host.

| Checkpoint | Isolated cache population | Offline lookup | Offline checksum pass |
| --- | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 35.33 s | <0.01 s | 1.69 s |
| Qwen3-VL-2B-Instruct | 133.74 s | <0.01 s | 7.85 s |

Cold timings use an empty Hub cache directory on the same machine. Lower-level caches and concurrent traffic can affect them. Cold and warm SHA-256 maps matched for both checkpoints.

- **Hugging Face at worker startup** adds no AWS storage. Fresh hosts repeat the download and require outbound access. This is the selected starting approach.
- **Private S3 snapshot** can enforce byte-for-byte manifests and remove the public provider from startup. Copy dereferenced assets under model and revision, with a dedicated read prefix. It adds storage, request costs, and duplicated weights.
- **EBS snapshot** can help a stable large model set. It adds snapshot retention and restore behavior, separate from the workload image.
- **Bundled image weights** simplify offline launch and increase image pull time, registry costs and licensing obligations. Keep code and checkpoint revisions independent for now.

## Real Qwen LoRA smoke

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
export REELGPT_SOURCE_REVISION=$(git rev-parse HEAD)
mkdir -p .local
run_qwen() {
  local run_id=$1 config=$2 dataset=$3
  shift 3
  uv run --locked --extra cpu python -m reelgpt.run \
    --id "$run_id" --config "$config" --input "$dataset" \
    --input fixtures/qwen/probes.json "$@" -- python -m reelgpt.train
}
run_qwen qwen-a fixtures/qwen-train.json fixtures/qwen-a/dataset.json
jq '. + {parent_run:"qwen-a"} | .settings.steps=1' fixtures/qwen-train.json > .local/resume.json
run_qwen qwen-a-next .local/resume.json fixtures/qwen-a/dataset.json \
  --input runs/qwen-a/adapter/adapter_config.json --input runs/qwen-a/adapter/adapter_model.safetensors
run_qwen qwen-b fixtures/qwen-train.json fixtures/qwen-b/dataset.json
uv run --locked --extra cpu python -m reelgpt.chat --probes fixtures/qwen/probes.json > runs/qwen-base.json
uv run --locked --extra cpu python -m reelgpt.chat --probes fixtures/qwen/probes.json \
  --adapter runs/qwen-a/adapter > runs/qwen-a-reloaded.json
uv run --locked --extra cpu python -m reelgpt.compare runs/qwen-a runs/qwen-a-next runs/qwen-b
```

The config exposes learning rate, steps, rank, alpha, target modules, seed, batch size, sequence length, device, and hourly cost. Continuation starts from the exact saved adapter and initializes a fresh optimizer. The runner copies and hashes each dataset, probe, and starting adapter file. The trainer compares frozen parameter hashes before and after, saves standalone safetensors, and records losses and peak memory. Use a CUDA environment and set the hardware device to cuda to collect CUDA peak allocation.

These single-run measurements used CPU BF16 and 135,168 trainable parameters. Inference time covers two warm probes after model load.

| Run | Loss | Train s | Two probes s | Peak RSS KiB | Max held-out logit change |
| --- | --- | ---: | ---: | ---: | ---: |
| A | 5.8071 → 5.6438 → 4.7221 | 118.42 | 4.28 | 1,447,352 | 2.1328 |
| A continued | 4.0973 | 53.65 | 3.31 | 1,357,860 | 1.4292 |
| B | 8.4040 → 7.7857 → 7.2245 | 137.53 | 3.71 | 1,429,740 | 1.9688 |

All runs preserved the same frozen parameter SHA-256. A and B began independently with distinct datasets. Continuation used A's exact adapter checksum and all three ending hashes differ. Separate processes loaded each adapter and produced different replies from the separately reloaded base. These results verify update, branching and restore mechanics.

## Synthetic media and video candidate

The FFmpeg build needs libx264, drawtext and flite. Phase 0B used FFmpeg 8.0.1 and DejaVu Sans. Media hashes may vary across codec, font and binary versions.

```bash
uv run --locked --extra cpu python -m reelgpt.media fixture runs/generated-media
uv run --locked --extra cpu python -m reelgpt.media inspect runs/generated-media/square-speech.mp4 \
  > runs/generated-media/metadata.json
uv run --locked --extra cpu python -m reelgpt.media frames runs/generated-media/square-tone.mp4 \
  runs/generated-media/frames --stride 4
uv run --locked --extra cpu python -m reelgpt.media audio runs/generated-media/square-speech.mp4 \
  runs/generated-media/audio.wav
uv run --locked --extra cpu python -m reelgpt.transcribe runs/generated-media/audio.wav \
  > runs/generated-media/transcript.json
uv sync --locked --project experiments/video
for n in 0 2 4 8; do
  uv run --locked --project experiments/video python experiments/video/smoke.py \
    --frame-dir runs/generated-media/frames --frames "$n" > "runs/generated-media/vl-$n.json"
done
uv run --locked --project experiments/video python experiments/video/smoke.py \
  --frame-dir runs/generated-media/frames --frames 2 --update > runs/generated-media/vl-update.json
```

The fixtures have generated squares, motion, an overlaid label, a tone track and synthesized speech. The extraction produced timestamped decoded frames and mono 16 kHz audio. Whisper tiny.en reported “A square moves across the screen” at 0–2 s. Frame and metadata reports are direct observations. Transcripts and model descriptions carry distinct source labels. [Whisper release](https://huggingface.co/openai/whisper-tiny.en)

The original Qwen3-VL-2B-Instruct checkpoint and processor loaded offline with BF16, Transformers 4.57.6 and isolated CPU torchvision 0.22.1. Single runs shared the machine with other work. Peak RSS includes paged model weights and does not reliably estimate changes in activation memory.

| Sampled frames | Visual tokens | Vision tensor | Inference s | Peak RSS KiB |
| ---: | ---: | --- | ---: | ---: |
| 0 | 0 | none | 15.13 | 3,235,692 |
| 2 | 35 | [140, 1536] | 14.93 | 3,103,100 |
| 4 | 70 | [280, 1536] | 21.70 | 2,929,728 |
| 8 | 140 | [560, 1536] | 47.31 | 2,411,720 |

The text-only model guessed blue. With the same prompt, the blue clip yielded “blue” and the orange clip yielded “orange” (2 frames, 35 visual tokens, 6.26 s). One CPU language-side update with two blue frames changed 4,096 LoRA B entries while the vision parameters were frozen. The final query projection used 8,192 trainable parameters, loss 13.8965 and 236.26 s. The earlier all-layer projection attempt was interrupted after more than eight minutes, so the runnable probe targets only the final language block. These tests exercise input conditioning and adapter mechanics. The video representation and training objective remain open. [Model and licence](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)

## Context distillation and Sakana checkpoints

```bash
uv run --locked --extra cpu python -m reelgpt.distill fixtures/distill/context.txt \
  fixtures/distill/prompts.json runs/teacher
jq '.settings.steps=1 | .settings.batch_size=1 | .settings.sequence_length=64' \
  fixtures/qwen-train.json > .local/distill-config.json
run_qwen qwen-distill .local/distill-config.json runs/teacher/dataset.json \
  --input runs/teacher/teacher.json
```

The pinned Qwen teacher produced two context-conditioned answers (“Pavo”). A fresh adapter took one optimizer step on the answers with the source context absent and student prompt tokens masked in the loss. Train time was 70.24 s with loss 9.3840. The teacher manifest records source hashes and generation settings. This validates the wiring. [Context distillation paper](https://arxiv.org/abs/2209.15189)

- **Doc-to-LoRA.** Cloned source at baa85db4d5df9b29d618af432d6ebf28b3ad5a29. Python 3.10 dry-run resolution succeeded with 309 packages. In a separate CPU environment with Torch 2.6.0, einops 0.8.1, jaxtyping 0.3.2 and NumPy 1.26.4, the upstream merger summed two synthetic deltas correctly. Before NumPy was installed jaxtyping failed with “name 'np' is not defined”. The hypernetwork module subsequently imported after installing Transformers 4.51.3, PEFT 0.15.2, datasets 3.6.0 and accelerate 1.6.0. The narrower environment used Torch's CPU wheel and did not install the CUDA-specific vLLM 0.8.5.post1 or the upstream CPython 3.10 FlashAttention wheel. The public Gemma checkpoint was statically inspected without deserialization. Its 1,261,017,534-byte archive references six non-default Python globals, including Sakana configuration classes. The documented loader explicitly disables weights-only mode and the smallest base, Gemma 2 2B IT, is gated. A reviewed weights-only path or upstream safetensors release, approved base access and suitable GPU remain prerequisites for full inference. [Official release](https://github.com/SakanaAI/doc-to-lora)
- **Doc-to-LoRA operations.** Source inspection shows that internalize replaces cached deltas, reset restores the original layer forwards, and combine explicitly aggregates chunks. The forward path exposes generated delta tensors. The CPU composition test used synthetic tensors. Generation from an original document, exporting its PEFT adapter and querying without the document remain unverified at runtime. The inspected API indicates multiple internalize calls overwrite the previous cached delta.
- **Text-to-LoRA.** Cloned source at 8ba77493eb8c732bac41c22ca76117dcacfcf2a4. Python 3.10 dry-run resolution succeeded with 251 packages. Static inspection of the 262,607,546-byte Mistral hypernetwork found zero non-default pickle globals. This supports investigating a weights-only path but does not establish loader compatibility. The CLI contains a PEFT export path. Gemma 2 2B IT is the smallest base and is gated. Public Mistral 7B plus the embedding model exceeds available local RAM. The upstream vLLM 0.5.4 and Torch 2.4 requirements differ from both current environments. The release checkpoint was never deserialized. [Official release](https://github.com/SakanaAI/text-to-lora)

## AWS operational checks

The selected working profile is reelgpt-gpu in us-east-1. The default profile resolved to the same account. A work-project profile had expired credentials and was left unchanged. The old terminated benchmark instance was absent from both EC2 DescribeInstances and the selected account's us-east-1 CloudTrail Event History lookup by resource ID. CloudTrail Event History covers 90 days, so these checks leave the original account unresolved. The preexisting account quota was 0 G/VT vCPUs with no quota-change history. The requested increase is four vCPUs in us-east-1. AWS opened a support case. A prior benchmark establishes the instance type and region but cannot establish that the launch used the same account or quota.

```bash
export AWS_PROFILE=reelgpt-gpu AWS_REGION=us-east-1
infra/preflight.sh "$AWS_REGION"
aws service-quotas list-requested-service-quota-change-history-by-quota \
  --region "$AWS_REGION" --service-code ec2 --quota-code L-DB2E81BA \
  --query 'RequestedQuotas[].[Status,DesiredValue,Created,LastUpdated]'
```

The Phase 0B storage stack names are safe to use with the runbook's CloudFormation output commands. The registry has one CUDA image tagged with its build source revision d2a9bd0. The image digest is sha256:44a3778358149a291fcdda4dbfea1e249658bda10b48d6b8350bbe2f52798d97 and AWS reports 3,142,019,802 compressed bytes. The versioned bucket round-tripped fixture inputs and a real Qwen adapter byte-for-byte. The stored local comparison runs and cache hash manifests occupied 2,815,746 bytes across 54 objects when measured. They contain generated datasets and trained deltas. Model weights reside in the local cache.

The first worker CloudFormation deployment was rejected because AWS requires compute environments to be created enabled. The deploy path now creates a dedicated empty queue and disables the zero-minimum environment before staging any work. The guarded smoke accepts queued work while the environment cannot launch compute. EventBridge Scheduler arms independent job termination and compute disable actions before launch mode enables the environment. The queue-only path exercises termination without creating a host. A conditional S3 write permits one launch per stack name and bucket.

```bash
export AWS_DEFAULT_REGION="$AWS_REGION"
output() {
  aws cloudformation describe-stacks --stack-name "$1" \
    --query "Stacks[0].Outputs[?OutputKey=='$2'].OutputValue | [0]" --output text
}
bucket=$(output reelgpt-phase0b-storage Bucket)
worker=reelgpt-phase0b-worker
compute=$(output "$worker" Compute)
aws batch describe-compute-environments --compute-environments "$compute" \
  --query 'computeEnvironments[0].[state,status,computeResources.desiredvCpus]'
# Confirm DISABLED, VALID and zero desired vCPUs before either run.
# Use queue-only to exercise the deadline with no compute.
job=$(infra/guarded-smoke.sh "$worker" "$bucket" queue-only 0.8048)
aws batch describe-jobs --jobs "$job" --query 'jobs[0].[status,statusReason,container.logStreamName]'
```

Once four on-demand G/VT vCPUs are approved, use launch in place of queue-only and the same pinned image. The independent cleanup cutoff is 60 minutes from scheduling, which leaves margin under the two-hour cumulative GPU lifetime cap for retry and drain. The worker AWS Batch attempt has a 15-minute running timeout. Watch the specific project's host through termination and reconcile its lifetime, including boot, image pull, and drain.

The pricing reconciliation before any host launch reserved about USD 1.63 for a two-hour G6 lifetime with gp3 and IPv4, and about USD 0.18 for an hour of the Standard c6i.xlarge diagnostic. Requests and logs leave a combined one-off estimate below USD 2, well within the USD 10 authorization. An expected 25-minute CPU window is roughly USD 0.075 including disk/IPv4, before any drain. Keeping the image costs about USD 0.31 per month. Current S3 artifacts add well under USD 0.01/month in storage. Replace or delete the image when it is superseded. [Virginia EC2 catalog](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.csv) · [ECR pricing](https://aws.amazon.com/ecr/pricing/) · [S3 pricing](https://aws.amazon.com/s3/pricing/) · [VPC pricing](https://aws.amazon.com/vpc/pricing/)

### Cloud results and remaining GPU blocker

- The guarded c6i.xlarge job ran the existing synthetic training and reload smoke from the pinned CUDA image. Batch reported SUCCEEDED with exit 0. The workload ran for 9.04 s (Batch running interval 13.91 s). PyTorch reported 2.7.1+cu126 with the job using CPU. The four losses were 3.4564, 3.4367, 3.4080 and 3.3717. CloudWatch recorded successful input checksums, and S3 returned the base, saved adapter, evaluation and completion marker. This verifies image pull, container execution, job role access, persistent artifacts and logs.
- CloudTrail paired the CPU launch at 01:11:27 UTC on 2026-11-28 with its termination at 01:16:37 UTC. The tagged active-instance and EBS inventories were empty at the later recheck. That interval costs approximately USD 0.0154 for EC2, gp3 and IPv4 using public rates. Estimated total one-off spend is below USD 0.03 including lightweight S3 requests and logs. These public-rate estimates exclude any taxes or credits.
- The GPU compute environment stayed disabled throughout its queue test. The independently scheduled action moved the queued job to FAILED with the exact reason “ReelGPT independent cleanup deadline”. CloudTrail recorded Scheduler's successful TerminateJob call at 01:15:08 UTC and its separate successful UpdateComputeEnvironment call for the CPU environment at 01:34:35 UTC. The GPU environment is DISABLED and VALID with zero desired vCPUs. No GPU host launched. Real driver and CUDA device access, container GPU execution, CUDA training and peak VRAM remain unverified.
- The 4-vCPU quota request is CASE_OPENED and the applied G/VT quota remains **0**. A GPU job requires an applied value of at least 4 and available L4 capacity. Verify CUDA availability and the reported device on the first real run. The smoke metrics already report the assigned GPU and peak CUDA memory when the device is CUDA.
- The S3/ECR storage stack and disabled GPU Batch stack are retained for follow-up. The temporary CPU stack was removed after its evidence was preserved. The versioned bucket prefix phase0b/cloud-evidence/ contains the CPU result and logs, lifecycle timestamps, and GPU cancellation result. The phase0b/local-runs/ prefix retains the full local run artifacts. The final S3 inventory contained 80 current objects totaling 2,945,488 bytes, and the image accounts for roughly USD 0.31/month ongoing.
