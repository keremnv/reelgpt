# E02 · Chunked loss, recovery and hardware gate

10 December 2026 · [Preregistered thresholds](e02-memory-protocol.md) · [Frozen four-arm protocol](e02-representations.md) · [Permission resolution](e02-permission-resolution.md)

The reference's full-sequence FP32 logits copy caused the original L4 failure. The 512-position loss candidate passes the fixed CUDA equivalence thresholds and completes AdamW updates at all four full lengths on one L4. Arm D fits above the prior 18 GiB planning target. The original E02 corpus stays gated on permissions.

## Repository and memory diagnosis

The clean local and freshly fetched GitHub branches both started at `22fd02497ce1a6bc2373f2b106aa3cc0b0cb7d12`. The prior G0/G1, E01 and E03 files, the 63-item input and the four-arm matrix remain unchanged. The E02 memory validation binds the existing G1 settings and worker dependencies with separate hashes.

| Component | Evidence at 4,969 positions |
| --- | --- |
| Frozen parameters | G1 recorded 5.10 billion model parameters. The earlier L4 test measured the resident model around 9.5 GiB before training activations. |
| Full vocabulary head | Gemma computes a 4,969 × 262,144 BF16 logits matrix of 2.43 GiB, then applies its final logit soft cap. Unfused intermediate soft-cap outputs can add another full-width buffer. |
| Cross-entropy | The pinned Transformers model uses FP32 logits for cross-entropy and the underlying op forms log probabilities for gradients. The prior C and D failures requested 3.10 and 4.85 GiB during the forward, exactly the calculated sizes of their full FP32 logits copies when rounded. |
| Attention, activations and gradients | Eager attention forms a dense eight-head score tensor. At 4,969, one such tensor is about 0.37 GiB in BF16 or 0.74 GiB in FP32. The mask, repeated K/V, MLP intermediates and retained late-layer activations contribute to peak demand. Four late Q/output modules carry adapter gradients, with frozen weights still used for hidden-state backpropagation. These allocations can matter after the vocabulary spike is removed. |
| Optimiser and adapter | 131,072 FP32 adapter parameters, their gradients and two FP32 moments amount to about 2 MiB together, excluding small counters or scratch. They cannot account for the multi-GiB forward failures. |

The new allocator trace independently located the exact failure in Transformers' `ForCausalLMLoss` at `logits.float()`. At 4,969 the backbone ended with 15.08 GiB live and 15.88 GiB peak allocated. The head raised live allocation to 17.51 GiB. At the failed FP32 conversion, 19.93 GiB was already allocated and the cast requested another 4.85 GiB. At 1,410 the reference completed backward at 16.02 GiB peak allocated. These values show the retained backbone contribution and the distinct head and loss spike. [Original measured allocation](../../results/gemma/completion/shape-memory.json) · [New reference CUDA trace](../../results/gemma/e02-memory/l4-v1/reference-profile.json) · [Pinned Gemma worker](../../experiments/gemma/e02/memory_worker.py)

An isolated head test for the initial 128-position mechanism on CPU used the actual 262,144 vocabulary width at 513 positions and a reduced hidden width of 32. The reference retained a 256.5 MiB BF16 soft-cap tensor and a 513 MiB FP32 log-probability tensor for backward, in addition to the static head. The chunked path retained no vocabulary-width tensors across the forward/backward boundary. The two losses matched exactly. The increase from initial to peak process RSS was 2,054 MiB for the reference and 455 MiB for the candidate. This measures the output-head mechanism in isolation. The full L4 allocation also depends on the real backbone, CUDA kernels and its allocator. [Reference CPU profile](../../results/gemma/e02-memory/cpu-head-reference.json) · [Chunked CPU profile](../../results/gemma/e02-memory/cpu-head-chunked.json)

## Numerical and checkpoint results

Both candidates use the exact Gemma transformer, frozen head, divide–tanh–multiply soft cap, shifted labels, FP32 cross-entropy and global mean over the same supervised tokens. They reuse eager attention and G1's existing LoRA and AdamW. Checkpointed recomputation covers only the output-head loss blocks. The accepted 512-position block uses 256 MiB for BF16 logits and 512 MiB for one FP32 copy. It retains the reference's final ignored logit row and preserves its zero loss and gradient contribution. Dropout, backbone execution and the training objective are unchanged. [Implementation](../../reelgpt/gemma_loss.py)

| Initial candidate, tiny BF16 Gemma 4 | Mean loss absolute error | Max per-token error | Gradient, gradient norm and AdamW update differences |
| --- | ---: | ---: | --- |
| 41 positions, BOS/EOS | 4.77e-7 | 9.54e-7 | Exact |
| 257 positions, interior mask | 4.77e-7 | 1.43e-6 | Exact |
| 513 positions, right padding | 0 | 1.43e-6 | Exact |

The tiny CPU model uses the actual Transformers Gemma 4 architecture with random weights and reduced width and vocabulary. The first candidate passed its three CPU cases and all CUDA loss and gradient limits. CUDA's 257-position masked case exceeded two adapter-update limits, however. Its largest gradient relative L2 error was 0.69%, but the largest update error was 5.70% relative and 0.00037675 absolute on an individual adapter weight. That attempt stopped before synthetic full-length updates. The second candidate retained the original thresholds and added a 769-position masked case that uses both blocks. All four CUDA cases passed. [First CUDA candidate](../../results/gemma/e02-memory/l4-v1/equivalence.json) · [Second preregistration](e02-memory-v2-protocol.md) · [Final CPU equivalence](../../results/gemma/e02-memory/cpu-equivalence-v2.json) · [Final CUDA equivalence by tensor](../../results/gemma/e02-memory/l4-v2/equivalence.json)

| CUDA input | Mean loss absolute error | Max per-target absolute error | Max per-tensor gradient L2 relative error | Max per-tensor update L2 relative error | Max adapter weight absolute error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 41 positions | 9.54e-7 | 7.34e-5 | 0 | 0 | 0 |
| 257, interior mask | 0 | 4.71e-4 | 0 | 0 | 0 |
| 513, right padding | 2.98e-8 | 1.18e-3 | 0.290% | 0.362% | 2.49e-5 |
| 769, interior mask | 1.49e-8 | 7.50e-4 | 0.736% | 0.308% | 1.71e-5 |

Max per-tensor gradient peak-relative error was 1.085%, and max gradient norm relative error was 0.192%, below the original 2.5% and 2% limits. The per-target reference was recomputed in FP32 from the stock model's logits. Small floating-point differences remain where the loss uses multiple blocks. This is numerical equivalence within stated bounds. An exact recovery claim concerns uninterrupted and resumed runs of the same implementation.

Local exact recovery on the tiny model used three processes and the existing G1 checkpoint writer. It matched uninterrupted training across all six updates, including checkpoint-boundary and final probe hashes, weights, counters and both moments in all four tiny-model slots. It rejected corrupted or missing state, the wrong foundation revision and the wrong loss contract. [Final local recovery](../../results/gemma/e02-memory/cpu-recovery-v2.json)

On the L4, three separate processes ran the uninterrupted reference, saved at update three and resumed to update six. All 11 checks passed. The resumed process restored the adapter, all 16 AdamW slots and both moment hashes at update three. It reproduced the subsequent losses, final adapter, optimiser counters and moments, and probe hashes exactly. The frozen foundation matched across all processes. The checks also rejected a changed loss path, a different model revision, and missing or corrupted checkpoint files. The six short G1 fixtures test recovery. The 769-position comparison and the four full synthetic updates exercise multiple blocks separately. [L4 recovery and checkpoint digests](../../results/gemma/e02-memory/l4-v2/recovery.json)

## Full-length inputs and AWS status

The formatter ran from original synthetic caption, speech and OCR observations using the pinned tokenizer. A/B share their synthetic observation content. C/D share a longer caption with the same synthetic speech and OCR, and formatting the very same C/D observations adds exactly 1,797 tokens in D. The worker recreates the synthetic tokens and verifies their hashes. All encoded inputs include the original BOS/EOS policy and contain zero masked batch padding and zero truncation. These are original diagnostic inputs with no PeerTube media or text. [Final synthetic manifest](../../results/gemma/e02-memory/l4-v2/input-manifest.json)

| Arm | Full input tokens | Allocated / reserved peak (GiB) | Forward / backward / AdamW (s) | Supervised tokens/s | Verified updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 1,410 | 12.30 / 13.39 | 0.328 / 0.193 / 0.0033 | 2,685 | 1 |
| B | 1,425 | 12.31 / 13.41 | 0.336 / 0.198 / 0.0005 | 2,668 | 1 |
| C | 3,172 | 14.17 / 15.11 | 0.997 / 0.490 / 0.0005 | 2,132 | 1 |
| D | 4,969 | 16.84 / 19.64 | 2.334 / 0.867 / 0.0005 | 1,551 | 1 |

These are single synthetic updates. Host process peak RSS was 11.67 GiB across the shape probe. Each adapter update advanced all 16 persistent AdamW slots and the frozen foundation digest matched before and after. Timestamps added 1,797 tokens and raised reserved peak by 4.53 GiB in this pair. D exceeded the earlier 18 GiB planning target by 1.64 GiB and remained below CUDA's 22.03 GiB capacity. That gives roughly 2.39 GiB between allocator peak reserve and device capacity before unrelated use. The measurement covers the required full-length update and leaves long-stream fragmentation unmeasured. The loss-only result fit, so no backbone gradient-checkpointing change was introduced. [Final four-arm trace](../../results/gemma/e02-memory/l4-v2/shapes.json)

## AWS and verified artifacts

After the user restored access to `reelgpt-alt`, the SDK verified Golden Hour Code account `394198294229`, eight free on-demand G/VT vCPUs and no existing workers or live G6 reservations. One direct Fleet request covered `us-east-1a`, `1b`, `1c`, `1d` and `1f`. EC2 reported insufficient capacity for `1a` and placed a single `g6.xlarge` with an L4 in `1f` at 11:13:12 UTC. The 39-minute forecast was USD 0.5306, including baseline gp3 and a public IPv4. Both candidates used the same image, host, verified model files and bounded deadlines. The first reached the equivalence gate and stopped. The second reused the ready environment without a second Fleet request.

The first worker source was `062ebba13625a263d281980e313e2a78b065ada5`. The passing worker source was `fdd5ec08bd2813349b56289284d8e94c9f93c627`. Both used PyTorch 2.7.1+cu126, Transformers 5.13.0, PEFT 0.18.1 and driver 580.178.04. Private, host-key-verified SSH returned 16 files from the first attempt and 35 from the second. Each matched its worker checksum again after extracting the final archive. The archive `.local/gemma-e02-memory-private.tar.gz` retains both source bundles, payloads, logs, raw numerical traces and synthetic checkpoints. Its SHA-256 is `b53416d47acc0de56f028bd13f01d94e9fad60c560dc2b857318e6c3b5127da7`. [First output checksums](../../results/gemma/e02-memory/l4-v1/worker-output.sha256) · [Final output checksums](../../results/gemma/e02-memory/l4-v2/worker-output.sha256)

EC2 entered `shutting-down` at 11:26:47 UTC after retrieval. This bounds compute usage at 13m 35s from launch, including startup, the rejected candidate and recovery. AWS accepted a single force termination after the worker spent more than five minutes in shutdown. The worker was confirmed terminated at 11:34:40 UTC, 21m 28s from launch. The detached network interface then disappeared from filtered inventory. The 11:36:16 UTC reconciliation verified zero workers, volumes, interfaces, addresses, keys, groups or launch templates. The Fleet was deleted. The estimated total at verified public list rates is **USD 0.187**, including USD 0.1822 compute, USD 0.0025 gp3 and USD 0.0019 IPv4 through cleanup. [AWS receipt](../../results/gemma/e02-memory/execution-receipt.json) · [AWS billable instance states](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-lifecycle.html)

## Reproduction and tests

The unchanged Gemma lock supplies the CPU and CUDA environments. All 63 regression tests passed with two existing PEFT warnings. Coverage includes masked and padded targets, chunk boundaries, frozen vocabulary parameters and permissions preserving the exact matrix. The G1 checkpoint schema still holds adapter, AdamW and RNG files with checksums. New run contracts bind the selected loss path and reject a mid-run switch.

```sh
uv sync --project experiments/gemma --locked --extra cpu
experiments/gemma/.venv/bin/python -m experiments.gemma.e02.cpu_equivalence LOCAL_EQUIVALENCE_JSON
experiments/gemma/.venv/bin/python -m experiments.gemma.e02.cpu_equivalence NEW_RECOVERY_DIR --recovery
experiments/gemma/.venv/bin/python -m experiments.gemma.e02.head_memory reference LOCAL_REFERENCE_PROFILE_JSON
experiments/gemma/.venv/bin/python -m experiments.gemma.e02.head_memory chunked LOCAL_CHUNKED_PROFILE_JSON
experiments/gemma/.venv/bin/python -m experiments.gemma.e02.prepare_memory PINNED_GEMMA_METADATA NEW_PRIVATE_PAYLOAD
cmp NEW_PRIVATE_PAYLOAD/manifest.json results/gemma/e02-memory/l4-v2/input-manifest.json
REELGPT_FALLBACK_AZS='us-east-1c us-east-1a us-east-1f us-east-1b' \
  infra/stage1/run-fleet.sh NEW_PRIVATE_PAYLOAD NEW_PRIVATE_RUN gemma-e02-memory
(cd NEW_PRIVATE_RUN/collected && sha256sum -c output.sha256)
```

The payload contains only the synthetic manifest. The GPU worker profiles the stock loss and runs the short reference/candidate gate before the four full-length shapes. It then checks recovery in fresh processes. The private output includes both synthetic checkpoints and their source bindings.

## E02 readiness

**The technical validation criteria passed. The data gate remains closed.** The experiment still requires a common 63-item permissioned stream. Keep the frozen arm definitions, seeds 42 and 43, exposure order, checkpoints and no-replay policy. The permissions register identifies the missing grant for each record and the potential acquisition cases. It does not approve any training launch. [Permission resolution](e02-permission-resolution.md)
