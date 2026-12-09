# Gemma 4 E2B IT · Runtime and sequential learning validation

9 December 2026 · [Decision 0003](decisions/0003-open-ended-learning.md) · [Experience store design](experience-store.md)

This milestone tests the accepted Gemma foundation with the existing sequential LoRA learner. G0 loads the official model and measures single-request text chat. G1 checks raw next-token learning and fresh-process continuation on a six-exposure mechanics fixture. The AMI evidence remains the historical Qwen reference. [AMI baseline](ami-learning-results.md) · [Order reversal](ami-order-reversal.md)

## Model and compatibility

The checkpoint is `google/gemma-4-E2B-it` at `4adf15748de9e1a0097b6274cee9c15836c41c37`. The Hub API reported an ungated Apache-2.0 release. The worker fetches the 10,246,621,918-byte safetensors file and six processor, tokenizer and configuration assets by immutable revision, verifies all seven SHA-256 digests, then runs offline. Transformers 5.13.0 loads `Gemma4ForConditionalGeneration` through `AutoModelForMultimodalLM` and `Gemma4Processor` with `GemmaTokenizer`. The full checkpoint has 5,104,297,504 parameters including its unused audio and vision components. [Official model card](https://huggingface.co/google/gemma-4-E2B-it) · [Apache-2.0 licence](https://gemma.ai/resources/apache-2/) · [Transformers implementation](https://huggingface.co/docs/transformers/model_doc/gemma4) · [Asset checksums](../infra/gemma/model.sha256)

| Area | Reused | Gemma-specific boundary |
| --- | --- | --- |
| Runtime | Frozen weights and PEFT inference reload | The existing chat CLI pins Qwen and uses the causal-LM loader. G0 uses the official multimodal class and processor with text-only tensors, the official Jinja template, thinking disabled and official generation stop IDs. |
| Learning | Phase 2 raw example builder, sequential one-example AdamW updates and safetensors checkpoint writer | Gemma supplies explicit BOS 2 and EOS 1. The historical Qwen call still uses its existing raw delimiters. G1 masks BOS and supervises original fixture tokens plus EOS. |
| LoRA | Frozen foundation with small, zero-contribution PEFT adapters | Gemma's late text blocks share K/V with earlier blocks. G1 targets Q and attention output in text layers 31–34, three sliding and one full-attention block. It verifies each target as a linear module and validates the resulting 131,072 trainable parameters. |
| Recovery | Stage 1's separate-process comparison, saved adapter, AdamW and RNG | Restoration binds the checkpoint to the base revision, worker commit, exact tokenised fixture, runtime settings, file hashes and next exposure ordinal. |
| Research data | The AMI manifests provide exact source/window membership, order and evaluation inputs | The historical 39,287 tokens per seed depend on Qwen's tokenizer and boundary encoding. Gemma needs a separate ordered token manifest before that baseline. |

The new environment is isolated from the historical root lock. It pins PyTorch 2.7.1 with CUDA 12.6 wheels, Torchvision 0.22.1, Transformers 5.13.0 and PEFT 0.18.1. Its lock includes the rest of the environment. The Gemma worker reuses the bounded Fleet launcher and private host-key-verified SSH retrieval. [Gemma lock](../experiments/gemma/uv.lock) · [Historical trainer](../experiments/phase2/train_eval.py) · [Historic AMI manifest](../results/ami/input-manifest.json) · [Reversal manifest](../results/ami-reversal/ordered-manifest.json)

## Frozen protocol

G0 measures five single-request chats after a short warm-up using BF16 and SDPA. Prompt throughput comes from a separate cache-building forward pass. Time to first token and completion time come from the greedy generation pass, with host-side synchronization around GPU work. Decode throughput counts generated tokens after the first over the remaining generation time. Token counts include a stop token when emitted. Model load timing uses verified local checkpoint files. It excludes network transfer and processor loading.

G1 uses BF16 foundation weights, rank 4, alpha 8, zero dropout, FP32 trainable adapter weights, seed 42 and persistent AdamW at 3e-4 with zero weight decay. Six short original mechanics strings form one fixed ordered stream. Labels are the original tokens and document EOS under causal next-token loss. The fixture is separate from the experience corpus and the chat prompts. It measures the mechanics of learning on a bounded sequence.

The worker compares an uninterrupted six-update run with a fresh adapter independently trained for the same first three updates. It reloads that intermediate checkpoint in a separate process, verifies the boundary snapshot, and trains updates four through six. The preregistered comparison is exact with eager attention, deterministic PyTorch algorithms, disabled TF32 and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. It compares losses, adapter hashes, probe logits, AdamW counters and both moment tensors. A separate inference process loads the final adapter with training disabled. Negative checks exercise missing checkpoints, missing optimiser state, corrupted bytes and a different base revision. [Frozen protocol](../experiments/gemma/protocol.json) · [Validation code](../experiments/gemma/validate.py)

## G0 · Text runtime

All five text-only chats produced text. The processor's token IDs matched re-encoding the official rendered template, with BOS present once at the start and no media inputs. The model loaded in 65.38 seconds from verified local files. The worker reported driver 580.178.04, 22.49 GiB visible VRAM and 15.01 GiB usable host RAM. G0 peaked at 9.54 GiB GPU allocated, 9.61 GiB reserved and 9.91 GiB process RSS. [Raw generations, tokens and timings](../results/gemma/g0.json)

| Single-request metric | Median | Range |
| --- | ---: | ---: |
| Prefill throughput | 575.0 tokens/s | 484.3–658.9 |
| Time to first token | 63.2 ms | 63.0–64.9 ms |
| Decode throughput after the first token | 16.30 tokens/s | 16.22–16.34 |
| End-to-end generation | 3.93 s | 1.23–3.95 s |

The arithmetic answer correctly returned four marbles and stopped after 20 new tokens. The four open-ended or formatting prompts reached the 64-token cap. The postcard included a complete two-line option, then began a second option and ran out of tokens. These are warm, batch-one measurements on prompts of 30–41 input tokens. They establish that the official checkpoint fits and can serve short text turns on an L4. Reply completion, long contexts and concurrent traffic need separate measurements.

## G1 · Sequential learning and recovery

The uninterrupted arm completed six updates and 104 supervised tokens. Synchronized update time was 0.694 seconds in total, including the first update. That is 8.65 updates/s and 149.9 supervised tokens/s, with a median of 93.6 ms per update. Training peaked at 9.65 GiB allocated and 9.70 GiB reserved GPU memory. Peak reference-process RSS was 11.80 GiB, which includes loading and verification. These timings describe sequences with 15–20 supervised tokens and exclude foundation load, process startup, parameter hashing and checkpoint I/O. [Uninterrupted trajectory](../results/gemma/reference.json)

The two independent initial adapters had identical weights and a zero initial contribution. The adapter changed with exposure, while the SHA-256 over frozen foundation parameters matched before and after updates in each process. After exposure three, a fresh process recovered the adapter and all 16 AdamW slots. Step counters, first and second moments, and probe logits matched the saved boundary exactly. Losses at exposures four through six and the final adapter, optimiser and logits matched the uninterrupted run exactly. Final counters reached six. The logit probes use fixture prefixes as fingerprints of model state. [Saved prefix](../results/gemma/save.json) · [Resumed trajectory](../results/gemma/resume.json)

The separate inference process restored the final adapter, reproduced its digest and the two logit fingerprints, and generated a text reply. Its generation used eager attention, so the conversational output is a reload check. The base chat used SDPA. The negative cases rejected an absent checkpoint, an absent optimiser, altered optimiser bytes and an incompatible model revision. All 15 worker checks passed. [Fresh inference](../results/gemma/inference.json) · [Worker checks](../results/gemma/summary.json) · [Step-three manifest](../results/gemma/step-3-manifest.json) · [Step-six manifest](../results/gemma/step-6-manifest.json)

## AWS runtime, cost and artifacts

Golden Hour Code reported eight on-demand G/VT vCPUs and zero active instances at preflight. The first multi-zone request allocated zero hosts and was deleted. One bounded retry with the AMI capacity wait allocated a single `g6.xlarge` in `us-east-1a`. The run used direct EC2 Fleet and private SSH retrieval. The worker ran `79988578b42a6c9810fa55f9f98fbbcbee7b5c30`, built on CPython 3.11.18. Its container image ID and package versions are recorded. [AWS and artifact receipt](../results/gemma/aws-and-artifact-receipt.json) · [Installed packages](../results/gemma/python-versions.txt)

The instance launched at 14:16:21 UTC and entered `shutting-down` at 14:27:59 UTC. Using that 698-second interval as the compute bound gives USD 0.156042 at the verified Virginia rate of USD 0.8048/h. Including the 60 GiB gp3 root device and one public IPv4 through inventory verification gives **USD 0.159656** at list rates, against the 30-minute host estimate of about USD 0.41. This estimate precedes billing reconciliation. AWS charges for instance usage stop at `shutting-down`. [EC2 pricing](https://aws.amazon.com/ec2/pricing/on-demand/) · [EC2 instance states](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-lifecycle.html) · [EBS pricing](https://aws.amazon.com/ebs/pricing/) · [IPv4 pricing](https://aws.amazon.com/vpc/pricing/)

EC2 remained in `shutting-down` for over five minutes. After retrieving and verifying the artifacts, we requested forced termination of the run's instance. AWS confirmed termination at 14:34:51 UTC. The final inventory showed zero active hosts in the account and zero run volumes, key pairs, security groups or launch templates. [Cleanup record](../results/gemma/aws-and-artifact-receipt.json)

All 38 worker files passed SHA-256 verification after SSH retrieval and again after extracting `.local/gemma-g0-g1-private.tar.gz`. The private archive contains the exact source and payload bundles, logs, model-file verification, raw outputs and both adapter, AdamW and RNG checkpoints. The repository contains measurements, raw fixture generations and checksum manifests. [Archive receipt](../results/gemma/aws-and-artifact-receipt.json) · [Worker file digests](../results/gemma/worker-output.sha256)

## Recommendation

Gemma 4 E2B IT is ready for the chronological AMI research baseline under the tested BF16 LoRA configuration. First build and verify a Gemma-tokenised schedule from the original 320 ordered windows and fixed held-out set. Check the longest sequences against the configured limit and the L4's memory. Use the same Gemma template and decode settings across the base and both trained arms. Preserve the existing prompts, raw generations and supervised-token counts. The four cap hits in the G0 sample give a reason to retain paired longer decoding when assessing response completion.

The exact recovery guarantee was measured on one L4 with short sequences, one seed and deterministic eager attention. AMI exposure behaviour, recovery under faster kernels and resource requirements for longer sequences remain unmeasured. The Gemma worker is a separate experimental entry point that can use the historical trainer's raw example and checkpoint helpers. [Decision 0003](decisions/0003-open-ended-learning.md) · [AMI baseline](ami-learning-results.md)

## Reproduction

Use a fresh private input and run directory from a committed checkout. The launcher includes the exact Git source in the bundle. It establishes the SSH host key from the authenticated EC2 console, retrieves results and verifies the worker's checksums before teardown. The job deadline is 24 minutes from the Fleet request, retrieval stops at minute 26, the guest shuts down after 27 minutes and the Fleet expires at minute 30. [Fleet launcher](../infra/stage1/run-fleet.sh) · [Gemma worker](../infra/gemma/worker.sh)

```sh
umask 077
mkdir -p .local/gemma-validation-input
cp experiments/gemma/protocol.json .local/gemma-validation-input/manifest.json
REELGPT_AZ=us-east-1d REELGPT_FALLBACK_AZS='us-east-1c us-east-1f us-east-1a us-east-1b' \
  infra/stage1/run-fleet.sh .local/gemma-validation-input .local/gemma-validation-run gemma
(cd .local/gemma-validation-run/collected && sha256sum --check output.sha256)
```

The root test suite passed all 38 tests with two existing PEFT warnings. It covers explicit raw BOS/EOS, the historical raw delimiters, overflow rejection and fail-closed checkpoint validation. The historical AMI manifests, results, root lock and Qwen LoRA configurations match the pre-milestone commit. Local checks also used the isolated Gemma environment to parse the official template, inspect the real model's target shapes without weights and reproduce a six-update trajectory across three processes on a tiny, randomly initialised BF16 CPU model. [Gemma regression tests](../tests/test_gemma_validation.py)
