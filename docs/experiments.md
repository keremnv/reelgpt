# Experiment and checkpoint conventions

Each local run owns `runs/<run-id>/`. A remote attempt uses its AWS Batch job ID in `s3://<bucket>/runs/<job-id>/`; a fresh submission gets a new ID. Inputs are passed as regular files with distinct basenames. For a volume of clips or a directory checkpoint, provide an archive plus an internal file manifest and let the workload unpack it.

| Artifact | Contents |
| --- | --- |
| `config.json` | Base ID and immutable revision, seed, hardware/rate, and workload settings |
| `inputs/` | Exact copies of supplied files, including training data and held-out prompts where applicable |
| `manifest.json` | SHA-256 of each input, config and lock file, command, Python, source revision and optional Batch job ID |
| `base/`, `adapter/` | Fixture checkpoint directories. Use safetensors for weights when supported |
| `metrics.json` | Per-step loss, peak process RSS and CUDA allocator memory where applicable, hardware and checkpoint digests |
| `evaluation.json` | Prompt-indexed before/after outputs and fixture logits |
| `result.json` | Exit status, elapsed workload seconds and rate-based estimate. For S3, uploaded last as a completion marker |

The runner sets `REELGPT_RUN` to the output directory and snapshots files before launching the command. Run against those copies. Record the actual model and tokenizer/processor revisions, chat template, prompt and decoding settings, dtype, sequence length and preprocessing in each real workload's config. Pin a registry image digest for remote runs and capture the source commit from a clean checkout. The recorded runtime starts immediately before the subprocess. For actual AWS costs include image pull, startup, idle drain, storage and network charges.

Fork independently from the same immutable base and compare its digest across runs. Record parent run and checkpoint hashes in config for sequential updates. Keep the optimizer/scheduler state and RNG state if exact mid-training resume matters. The smoke test verifies restoration for inference. To replay it outside pytest, supply `probes.json`, `base/config.json`, `base/model.safetensors`, `adapter/adapter_config.json` and `adapter/adapter_model.safetensors` as separate `--input` arguments and invoke `python -m reelgpt.smoke --evaluate-only`. It runs in a fresh process with held-out token prompts and no training dataset. Compare logits as well as decoded output because greedy output can stay unchanged.

For future conversational evaluation, start each probe with a fresh chat and the same neutral template, no training clips, captions, examples, history, retrieval or prior replies. Keep probe categories for direct recall, paraphrase, unprompted transfer, retention after further learning, and general chat drift. Save raw outputs, and preregister scoring and generation seeds before comparing arms. GPU kernels can produce small cross-hardware or cross-version differences despite fixed seeds.

## Research index

**Latest results** · [B.3 upper-layer MLP ablation](open-video-stage-b3-results.md) follows [B.2](open-video-stage-b2-results.md). See the [handover](../HANDOVER.md) for the work order.

| Track | Scope and status |
| --- | --- |
| Phase 2, longitudinal and association studies | Historical Qwen research. [Phase 2](phase2-results.md) · [Longitudinal](longitudinal-study.md) · [Associations](association-trials.md) |
| Stage 1 modality | Eight privately permitted extraction/interpretation diagnostics, with a separate original learning fixture. [Corpus audit](stage1-corpus.md) · [Diagnostic results](stage1-diagnostic-results.md) |
| Qwen 3 VL video smoke | Synthetic frames passed directly to the model in a diagnostic. [Smoke implementation](../experiments/video/smoke.py) |
| AMI transcript and order control | Completed Qwen chronological and meeting-block reversal studies. [Chronological](ami-learning-results.md) · [Reversal](ami-order-reversal.md) |
| Gemma G0/G1 and E01 | Runtime/recovery validation, chronological AMI baseline and longer decoding. [Validation](../results/gemma/summary.json) · [E01](gemma/e01-chronological-ami.md) · [Longer decoding](gemma/e01-e02-completion.md) |
| Gemma PeerTube E02 | Four-arm comparison on the original 63 experiences. L4 synthetic validation passed. Item-level permission gate remains closed. [Protocol](gemma/e02-representations.md) · [Memory](gemma/e02-memory-results.md) · [Permissions](gemma/e02-permission-resolution.md) |
| E03 | Ingestion, observation and deduplication audit. [Results and regression coverage](gemma/e03-ingestion-audit.md) |
| Open video | Audited Commons/Netflix pilot corpus, completed Stage A (`4` runs, `9` states), Stage A.1 dose-response & matched control (`70` video vs `70` control, `4` runs, `13` states), and Stage A.2 thematic concentration (`32` Food vs `32` Sci/Tech vs `32` Mixed, `6` fresh runs, `13` states, `780` generations). [Corpus and rights](open-video-corpus.md) · [Stage A protocol](open-video-behaviour.md) · [Stage A results](open-video-stage-a-results.md) · [Stage A.1 protocol](open-video-stage-a1-protocol.md) · [Stage A.1 results](open-video-stage-a1-results.md) · [Stage A.2 protocol](open-video-stage-a2-protocol.md) · [Stage A.2 results](open-video-stage-a2-results.md) |
| Gemma 4 LoRA architecture (`Stage B.1` & `Stage B.2`) | Architectural audit of pinned Gemma 4 E2B IT (`35` text layers, `L13`/`L14` KV-sharing hub, double-wide upper MLPs, PLE/multimodal isolation), **completed 9-arm Stage B.1 comparison (`B0..B5b`, `2` seeds, `19` evaluated states, `1,140` generations)** on Food/Cooking, and **completed Stage B.2 two-theme dose-response & MLP-attribution study at locked `N = 64`** (`48,619` Food vs `48,467` Sci/Tech tokens, `16/16` trajectories across `B0`/`B0r24`/`B5a`/`B5b` × `2` seeds, `33` states, `4,092` total 1T+MT generations, `0` numerical failures, `$5.15` AWS list cost, verified zero-resource teardown). `B5a` decisively outperformed parameter-matched `B0r24` (`NLL_DDI +0.2668` vs `+0.2142`, `MT_lexDDI +79.0` vs `-4.5`) with *smaller* total update norm (`4.30` vs `4.81`) and `2.6×` smaller attention norm, confirming MLP-specific value; full-depth `B5b` achieved the strongest symmetrical cross-theme separation (`NLL_DDI +0.4440`, `1T_lexDDI +79.0`, replicated `b-04`/`b-05`/`mt-r02`/`mt-a02` splits, `54.5%` update energy in `L15–30`) while leaving Gemma's RLHF assistant persona intact across all `33` states. Accepted `final4_qo_r4` baseline remains unchanged pending review. [Research & Qwen correction](gemma/lora-architecture-research.md) · [Stage B.1 protocol](gemma/lora-architecture-protocol.md) · [Stage B.1 results](open-video-stage-b1-results.md) · [Stage B.2 protocol](open-video-stage-b2-protocol.md) · [Stage B.2 corpus](open-video-stage-b2-corpus.md) · [Stage B.2 results](open-video-stage-b2-results.md) · [Layer map JSON](../results/gemma/lora-layer-map.json) |

Implementation questions about cadence, waiting, fairness, representation, promotion and retention live in the [experience-store open-question register](experience-store.md#open-decisions). The accepted architecture is recorded in [Decision 0003's addendum](decisions/0003-open-ended-learning.md#accepted-addendum--10-december-2026).
