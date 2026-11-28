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
