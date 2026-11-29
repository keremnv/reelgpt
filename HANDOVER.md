# ReelGPT Handover

29 November 2026 · [Private GitHub repository](https://github.com/keremnv/reelgpt)

The [main branch tip](https://github.com/keremnv/reelgpt/commits/main/) includes this handover (`git rev-parse HEAD` gives the exact checked-out revision).

## Overnight text-first longitudinal study (61 / 61 runs completed)

Provisionally text-first ingestion and longitudinal learning are complete on a bounded NVIDIA L4 (`g6.xlarge`, `us-east-1c`), covering **61/61** planned runs with zero failures (`frozen_unchanged == true` verified on every run). [Full longitudinal report, tables, raw replies, and next decisions](docs/longitudinal-study.md) · [Machine-readable summary](results/longitudinal/summary.json)

- **Offline ingestion & separated corpora.** [reelgpt/ingest.py](reelgpt/ingest.py) combines FFmpeg, multilingual `openai/whisper-small`, and `rapidocr-onnxruntime==1.4.4` with ASR-overlap, subtitle-vs-ASR, persistent-OCR, and speech-echo deduplication plus explicit `textless` handling. Ingested **107 real rights-cleared Wikimedia Commons short videos** (`106` unique text-bearing, `1` accidental duplicate, `105` captions, `55` OCR with `44` persistent overlays collapsed, `15` speech/subtitles) in 56 s on L4. Kept the **740-item Apache-2.0 text-only corpus** (`500` diverse, `120` coffee, `120` guitar) and **controlled synthetic association diagnostic** strictly separate.
- **Objective, LR, and session restoration.** On the real video-ingested corpus (`0→100`, 2 seeds), `chat` moved fresh conversation ~1.5–2× faster than `raw` at identical supervised target tokens (`86.6`), and ~3× stronger on controlled relational associations (`+2.57` vs `+0.88`). `3e-4` produced strong cumulative change with `0/39`–`1/39` conversational degeneracy through **500 exposures** (`txt500` and `vid500`), whereas `1e-3` crossed into factual drift, refusals, and lexical fever-dream collapse on repeated associations. Reloading adapter + AdamW state across session boundaries (`10, 25, 50`) matched continuous CUDA `bfloat16` training **bit-for-bit**.
- **Emergent topic bleed vs single-clip repetition.** Repeating 1 clip 100× memorized its loss (`2.88 → 0.24`) without bleeding its topic into chat, whereas 100 distinct coffee/espresso texts caused spontaneous unsteered drift in unrelated chats (turning a quiet Sunday fireplace into *"the gentle hum of the espresso machine"* and shifting an everyday item recommendation from *"a good book"* to *"a reusable coffee cup"* / *"a coffee maker"*).
- **Retention, order, conflict, and 1.5B backbone.** After 50 intervening unrelated exposures, `36%–98%` of coffee preference persisted and 25 re-exposures re-acquired **1.6×–4.8× faster** than initial learning. Identical 100-item multisets showed modest, consistent recency bias across both seeds. Controlled associations separated relational learning (`+2.57` / `+2.50`) from pure vocabulary shift (`vocab_only: −0.091`) and cleanly reversed under conflict relative to matched continued-congruent controls (`−1.25`). Secondary `Qwen2.5-1.5B-Instruct` runs (`3.47 GiB` VRAM, `30.4 ms/step`) replicated every mechanism with sharper conflict reversal (`−1.55`) and fewer canned assistant refusals.
- **Reconciled cost & teardown.** `54 min 26 s` billable L4 lifetime (**~USD 0.74** estimated vs USD 5 / 4-hour authorization). Post-teardown AWS inventory confirmed **0** active hosts, volumes, keys, security groups, and launch templates.

## First learning trials (multimodal video vs text comparison)

The controlled association experiment is complete across both the Qwen2.5-0.5B text/session-policy CPU runs and the full 12-report Qwen3-VL-2B-Instruct NVIDIA L4 (`bfloat16`) GPU matrix (all six arms at seed 42, symmetrical seed-43 replications for video and literal descriptions, and 2/4/8-frame VRAM and timing probes).

- **Cross-modal transfer replicated on GPU.** Subtracting reversed from paired exposures (cancelling shared baseline drift from identical target streams) gave send-16 fresh-text contrasts of **+0.510 / +0.568** for direct video (seeds 42/43) and **+0.682 / +0.638** for literal descriptions. On held-out clips, direct video led (**+1.139 / +1.180**), while literal descriptions still transferred back to held-out videos (**+0.659 / +0.730**) with zero pixel exposure (`text` alone: +0.018).
- **Qualitative split missed by exact-match counters.** Exact verbatim mentions stayed `0/3` everywhere, but raw replies revealed spontaneous blended bleed-through in the literal-description arms (“velvet morning light…”, “velvet lanterns glow softly…”) followed by single-word `"copper"` / `"c"` collapse on general and unrelated prompts at send 20. Direct video kept general chats coherent (23.0–25.5 words) while subtly coloring related nickname replies (“Velvet Vortex”, “Velvet Sidewalk”).
- **L4 cost, speed, and headroom.** On `g6.xlarge`, Qwen3-VL-2B-Instruct used **4.02–4.50 GiB** peak VRAM across text, descriptions, and 2/4/8-frame video (35/70/140 visual tokens) at ~0.038–0.064 s/update (~27 s per 20-send trial, ~19× faster than CPU). Combined AWS host time across the initial interrupted attempt (~60 min, auto-terminated by guest deadline) and the completed 12-report run (13 min 27 s billable) was ~73.5 minutes (~USD 1.00 estimated, well within the USD 5 / 2-hour cap), with cleanup verified.
- **Session policy and candidates.** Restoring saved adapter + AdamW state reproduced the continuous Qwen2.5 trajectory byte-for-byte across session boundaries; resetting AdamW diverged. SmolVLM2 and Gemma 4 E2B passed processor/skeleton checks (weights not yet loaded); Gemma 3n returned HTTP 403 pending license access.

[Protocol, exact commands, full L4 & CPU tables, raw replies, and modality implications](docs/association-trials.md)

## G6 follow-up

The alternate AWS profile has eight on-demand G/VT vCPUs in Virginia and its CloudTrail history confirms the previous G6 benchmark. AWS Organizations allows direct EC2 there while denying the Batch, CloudFormation and ECR calls needed for the managed workflow. The direct us-east-1c G6 verified NVIDIA driver 580.178.04, CUDA 12.6 and GPU access inside the pinned container. Both synthetic and real Qwen LoRA workloads passed. Qwen took 0.30 s for three GPU steps at about 1.00 GiB peak PyTorch allocation, with frozen weights unchanged and a verified fresh-process adapter reload. The GPU host terminated and the tagged volume, key, security group and launch template were removed. The run cost an estimated USD 0.12. The earlier quota case was left open as requested. [Direct GPU run and evidence](docs/phase0b.md#direct-g6-follow-up-in-the-alternate-account)

## Phase 0B summary

The [operational runbook](docs/phase0b.md) contains exact commands, measured results, installed checkpoint revisions and compatibility findings. The local environment now runs real frozen-base Qwen LoRA, fresh-process adapter reload, continuation, independent branches, context-distillation plumbing, and FFmpeg/Whisper with synthetic input. Qwen3-VL runs separately for text-only and video-conditioned probes.

- **AWS.** The dedicated S3/ECR stack and disabled Virginia GPU Batch environment are provisioned. A real CPU Batch smoke pulled the CUDA image, trained and reloaded an adapter, emitted CloudWatch logs and uploaded verified S3 artifacts. CloudTrail confirmed CPU host termination after 5 minutes 10 seconds, and the temporary CPU stack was removed. EventBridge Scheduler cancelled a queued GPU job without a host. The applied G/VT quota remains 0 and the four-vCPU request is CASE_OPENED. The original account's Batch run used CPU. See the G6 follow-up for live GPU results. Estimated one-off spend is below USD 0.03 and retained storage is about USD 0.31/month. [AWS results and exact commands](docs/phase0b.md#aws-operational-checks)
- **Learning mechanics.** Qwen trained two independent adapters with 135,168 trainable parameters. Both changed held-out outputs in a fresh process. One adapter continued from an exact saved parent, and all frozen base hashes matched. CPU train time was about 118–138 s for three steps and warm inference was about 3–4 s for two probes. A context-distillation smoke ran one student step. [Training commands and results](docs/phase0b.md#real-qwen-lora-smoke)
- **Video and alternatives.** Qwen3-VL loaded offline in an isolated environment. Its 2, 4 and 8 frame runs produced 35, 70 and 140 visual tokens. A final-language-layer LoRA update succeeded with the vision encoder frozen. FFmpeg and Whisper processed generated media offline. The Doc-to-LoRA module and synthetic composition kernel ran in an isolated CPU environment. Full Sakana weight execution still depends on checkpoint loading, base licence or memory as described in the runbook. [Media and alternative results](docs/phase0b.md#synthetic-media-and-video-candidate)
- **Open decisions.** Confirm the study objective and evaluation protocol, choose which video representations to compare and decide whether repeated downloads justify a private S3 model cache. The fixtures measured operational behavior. No scientific personality experiment or Instagram ingestion took place.

## Phase 0 foundation

The private repository contains locked CPU and CUDA environments, a minimal CI workflow, an experiment runner, a real adapter smoke test on synthetic data, architecture decisions, two research reviews, and CloudFormation templates and scripts for an AWS smoke run. [README](README.md) · [Decision log](docs/decisions/0001-phase-0.md) · [AWS runbook](docs/aws.md)

```mermaid
flowchart LR
    B["Identical pinned base"] --> A["Independent workload A"]
    B --> C["Independent workload B"]
    B --> E["Fresh held-out probes"]
    X["Immutable dataset snapshots"] --> A
    X --> C
    A --> CA["Checkpoint A"]
    C --> CC["Checkpoint B"]
    CA --> E
    CC --> E
    E --> R["Outputs and score deltas"]
```

The diagram depicts the shared experiment contract. Phase 0 ran a single synthetic adapter fixture and replayed it from its saved checkpoint. The first local text baseline is pinned in the [v0.1 baseline decision](docs/decisions/0002-v0.1-text-baseline.md). The learning objective, media representation and evaluation design remain open. [Experiment conventions](docs/experiments.md)

```mermaid
flowchart LR
    D["Developer or CI"] -->|build locally| I["Digest-pinned ECR image"]
    D -->|stage data and configuration| S["Versioned S3"]
    D -->|submit| Q["Batch queue"]
    I --> W["On-demand GPU worker"]
    Q --> W
    S -->|verified inputs| W
    W -->|artifacts| S
    W -->|logs| L["CloudWatch Logs"]
```

## Reproduce locally

```bash
gh repo clone keremnv/reelgpt
cd reelgpt
uv sync --locked --extra cpu
uv run --locked --extra cpu python -m pytest -q
uv run --locked --extra cpu cfn-lint -r eu-west-2 us-east-1 -t infra/storage.yml infra/worker.yml
for script in infra/*.sh; do bash -n "$script"; done
REELGPT_SOURCE_REVISION=$(git rev-parse HEAD) \
  uv run --locked --extra cpu python -m reelgpt.run \
  --id smoke-001 --config fixtures/smoke.json \
  --input fixtures/tokens.json --input fixtures/probes.json \
  -- python -m reelgpt.smoke
docker build --platform linux/amd64 --build-arg BACKEND=cpu -t reelgpt:phase0-cpu .
docker build --platform linux/amd64 -t reelgpt:phase0-cuda .
```

## Verification performed

| Check | Result |
| --- | --- |
| Locked CPU install and pytest | 2 passed. The updated adapter changed held-out predictions, and a fresh process reproduced them with checkpoint files and probes alone. Duplicate run ID and nonzero workload exit behavior also passed. |
| CPU Docker build and offline fixture | Passed. Four losses declined from 3.4564 to 3.3717, with 11.94 seconds workload elapsed and approximately 357 MiB process peak RSS. These are synthetic mechanics checks. |
| CUDA Docker build and imports | Passed. PyTorch 2.7.1+cu126, CUDA 12.6 userland and AWS CLI 1.46.3 loaded. Local GPU execution remains unverified. |
| AWS worker shell flow with local mock S3 | Passed. The worker verified checksums, uploaded checkpoint files and the completion marker, and rejected a corrupt bundle before writing a result. The rerun used a non-root container user to avoid the first attempt's bind-mount cleanup issue. |
| CloudFormation validation | Local cfn-lint 1.56.0 and shell syntax checks passed. AWS `ValidateTemplate` accepted both templates in London and Virginia. Account-aware change-set and live compute validation remain pending. cfn-guard was unavailable locally. |
| Hosted CI | [Initial GitHub Actions run](https://github.com/keremnv/reelgpt/actions/runs/46086662257) passed. |

## Local v0.1 baseline setup

```bash
uv run --locked --extra cpu python -m reelgpt.chat "What could I see on a rainy walk?"
```

The pinned Qwen2.5-0.5B-Instruct checkpoint and tokenizer loaded on CPU. One warm-cache offline run generated two fresh replies in 5.55 seconds with about 2.7 GiB peak RSS on this machine. A separately loaded, untrained LoRA reproduced both replies and the report recorded hashes for its config and weights. The CPU Docker image also generated a reply with networking disabled and the checkpoint cache mounted read-only. The Phase 0 synthetic fixture still verifies that actual training changes predictions. The expanded test suite passed locally with three tests, including a regression check for the exact neutral prompt and continuation decoding. [Local comparison commands](README.md#try-the-v01-text-baseline)

## Phase 0 AWS status and costs

The authenticated account checks are read-only. The `default` account has a 0 vCPU quota for on-demand G/VT, G/VT Spot and on-demand P in London and Northern Virginia. No running or stopped EC2 instance appeared in the 17 enabled regions. A direct Virginia check returned zero EC2 instances across all states and zero active or pending EC2 capacity reservations. A second CLI sign-in selected the same AWS account and confirmed these findings. Kerem subsequently provided a benchmark handoff that records a `g6.xlarge` in `us-east-1c`, followed by termination and an immediate cleanup check showing zero instances, EBS volumes, and key pairs. That was a separate benchmark. A fresh Phase 0 query through the configured profile still returned zero matching instances and 0 on-demand G/VT vCPUs. Launch eligibility in the benchmark account remains to be confirmed. G4dn and G6 appeared in London AZs a/b/c and Virginia a/b/c/d/f. G5 appeared in London a/b and the same Virginia AZs as G6. Default subnets in the offered AZs reported public IP assignment. Verify the selected subnet's route before deployment. Offerings describe the instance types listed for an AZ. [EC2 offerings API](https://docs.aws.amazon.com/cli/latest/reference/ec2/describe-instance-type-offerings.html)

Phase 0 deployed no stacks and started no GPU workers. See the Phase 0B cloud inventory for subsequent changes. A new G-series Batch worker needs four available on-demand G/VT vCPUs, an allowed spending limit, a suitable subnet and a pinned registry image. Preview the change set, then monitor the first job through worker termination. London G6 is about USD 0.52 for 30 minutes of host lifetime, and Northern Virginia is about USD 0.41. A month with twenty such runs, 10 GB S3 and a 5 GB registry image is about USD 11.06 or USD 8.87 respectively, before taxes, requests, log ingestion, data transfer and previous artifact versions. The previous benchmark type has one NVIDIA L4 with 24 GiB of VRAM. That is enough for the synthetic smoke, a good fit for short-context sub-1B text LoRA, and a reasonable starting point for limited-frame 2B video LoRA. Measure peak memory before extending frame count or context. [AWS G6 specs](https://aws.amazon.com/ec2/instance-types/g6/) [Price sources, commands and teardown](docs/aws.md)

## Research findings and open decisions

- LoRA and QLoRA provide low-cost, inspectable updates and clean rollback if the base is frozen. Continued pretraining can change measured behaviour, and the published Brain Rot experiment used a much larger text corpus. Context distillation is an explicit-teaching comparison. Doc-to-LoRA has released hypernetworks and evidence for fast document internalisation. Text-to-LoRA can generate a real adapter from a task description. Both leave spontaneous behaviour and sequential retention open. The review also sizes continued video-language training and discusses independent versus composed adapters. [Learning review with papers, official repos and pinned candidates](docs/learning.md)
- Meta documents receiving an `ig_reel` attachment and responding in user-initiated DMs. Reliable video bytes for third-party forwards and explicit permission for model training and checkpoint retention remain unresolved. Use owned, synthetic or rights-cleared clips supplied directly for the first experiments. [Instagram review](docs/instagram.md)
- Pending input from Kerem includes the approved AWS account/instance and budget, the objective and evaluation protocol for the first study, and the decision to test Meta's integration with an owned account. Qwen2.5-0.5B-Instruct is now set up for local inference. The remaining candidates were researched through papers and metadata. No live Instagram test or real-data learning experiment took place.

## Suggested sequence after review

1. Run the same synthetic checkpoint smoke on the approved GPU to verify CUDA, peak memory, actual runtime and, for Batch, end-to-end scale-down.
2. Use the pinned text baseline and preregister a tiny rights-cleared association experiment with opposing exposures, an unchanged baseline and an equal-token control. Agree on neutral chats, held-out concepts and prompts, blinded scoring, checkpoint cadence and a retention stage. Compare direct recall with spontaneous associations in unrelated fresh chats.
3. If the first protocol yields a measurable signal, choose whether to vary the adaptation method or the input modality first. A useful next comparison is frozen-vision video LoRA versus independent transcript and frame controls, with a fixed base/processor for the multimodal arms. Keep the full study pending methodology approval.
