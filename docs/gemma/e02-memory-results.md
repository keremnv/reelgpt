# E02 · Chunked loss, recovery and hardware gate

10 December 2026 · [Preregistered thresholds](e02-memory-protocol.md) · [Frozen four-arm protocol](e02-representations.md) · [Permission resolution](e02-permission-resolution.md)

The full-vocabulary loss is the first bottleneck to remove. The candidate passes local numerical equivalence and exact fresh-process recovery on a tiny BF16 Gemma 4 using the pinned stack. L4 equivalence and full-length AdamW validation remain pending AWS access. E02 remains blocked on both technical validation and corpus permissions.

## Repository and memory diagnosis

The clean local and freshly fetched GitHub branches both started at `22fd02497ce1a6bc2373f2b106aa3cc0b0cb7d12`. The prior G0/G1, E01 and E03 files, the 63-item input and the four-arm matrix remain unchanged. The E02 memory validation binds the existing G1 settings and worker dependencies with separate hashes.

| Component | Evidence at 4,969 positions |
| --- | --- |
| Frozen parameters | G1 recorded 5.10 billion model parameters. The earlier L4 test measured the resident model around 9.5 GiB before training activations. |
| Full vocabulary head | Gemma computes a 4,969 × 262,144 BF16 logits matrix of 2.43 GiB, then applies its final logit soft cap. Unfused intermediate soft-cap outputs can add another full-width buffer. |
| Cross-entropy | The pinned Transformers model uses FP32 logits for cross-entropy and the underlying op forms log probabilities for gradients. The prior C and D failures requested 3.10 and 4.85 GiB during the forward, exactly the calculated sizes of their full FP32 logits copies when rounded. |
| Attention, activations and gradients | Eager attention forms a dense eight-head score tensor. At 4,969, one such tensor is about 0.37 GiB in BF16 or 0.74 GiB in FP32. The mask, repeated K/V, MLP intermediates and retained late-layer activations contribute to peak demand. Four late Q/output modules carry adapter gradients, with frozen weights still used for hidden-state backpropagation. These allocations can matter after the vocabulary spike is removed. |
| Optimiser and adapter | 131,072 FP32 adapter parameters, their gradients and two FP32 moments amount to about 2 MiB together, excluding small counters or scratch. They cannot account for the multi-GiB forward failures. |

The published previous traces are aggregate allocator outcomes, so the new worker also records live and peak memory immediately after the backbone, after the head, after reference loss and after backward, with the allocation traceback at a failure. The reference profile is separate from the candidate updates. [Original measured allocation](../../results/gemma/completion/shape-memory.json) · [Pinned Gemma worker](../../experiments/gemma/e02/memory_worker.py)

An isolated head test on CPU used the actual 262,144 vocabulary width at 513 positions and a reduced hidden width of 32. The reference retained a 256.5 MiB BF16 soft-cap tensor and a 513 MiB FP32 log-probability tensor for backward, in addition to the static head. The chunked path retained no vocabulary-width tensors across the forward/backward boundary. The two losses matched exactly. The increase from initial to peak process RSS was 2,054 MiB for the reference and 455 MiB for the candidate. This measures the output-head mechanism in isolation. The full L4 allocation also depends on the real backbone, CUDA kernels and its allocator. [Reference CPU profile](../../results/gemma/e02-memory/cpu-head-reference.json) · [Chunked CPU profile](../../results/gemma/e02-memory/cpu-head-chunked.json)

## Numerical and checkpoint results

The candidate uses the exact Gemma transformer, frozen head, divide–tanh–multiply soft cap, shifted labels, FP32 cross-entropy and global mean over the same supervised tokens. It reuses eager attention and G1's existing LoRA and AdamW. Checkpointed recomputation covers only the output-head loss blocks. A block of 128 positions has 64 MiB of BF16 logits and 128 MiB for one FP32 copy. The implementation leaves dropout, activation checkpointing inside the backbone and the training objective untouched. [Implementation](../../reelgpt/gemma_loss.py)

| Tiny BF16 Gemma 4 test | Mean loss absolute error | Max per-token error | Gradient, gradient norm and AdamW update differences |
| --- | ---: | ---: | --- |
| 41 positions, BOS/EOS | 4.77e-7 | 9.54e-7 | Exact |
| 257 positions, interior mask | 4.77e-7 | 1.43e-6 | Exact |
| 513 positions, right padding | 0 | 1.43e-6 | Exact |

The tiny CPU model uses the actual Transformers Gemma 4 architecture with random weights and a reduced width and vocabulary. Reference and candidate start each case with the same adapter and optimiser state. Passing the CPU check supports the implementation and does not establish the pinned foundation's CUDA numerical results. The L4 worker gates full-length steps on the preregistered per-tensor tolerances on the actual Gemma checkpoint. [Local numerical comparisons](../../results/gemma/e02-memory/cpu-equivalence.json)

A separate CPU check used three fresh processes and the existing G1 checkpoint writer and restore path. The uninterrupted six-update run matched the three-update save and fresh continuation exactly at the boundary and after update six, including probe hashes, adapter weights, optimiser counters and both moments in all four tiny-model slots. It rejected corrupted/missing state, the wrong foundation revision and the wrong loss contract. The unchanged GPU G1 reference has 16 slots. The new AWS worker repeats the recovery comparison on the pinned foundation. [Local recovery record](../../results/gemma/e02-memory/cpu-recovery.json)

## Full-length inputs and AWS status

The formatter ran from original synthetic caption, speech and OCR observations using the pinned tokenizer. A/B share their synthetic observation content. C/D share a longer caption with the same synthetic speech and OCR, and formatting the very same C/D observations adds exactly 1,797 tokens in D. The worker recreates the synthetic tokens and verifies their hashes. All encoded inputs include the original BOS/EOS policy and contain zero masked batch padding and zero truncation. These are original diagnostic inputs with no PeerTube media or text. [Frozen synthetic manifest](../../results/gemma/e02-memory/input-manifest.json)

| Arm | Verified synthetic input tokens | Latest measurement |
| --- | ---: | --- |
| A | 1,410 | Pending L4 validation with the new loss |
| B | 1,425 | Pending L4 validation with the new loss |
| C | 3,172 | Pending L4 validation with the new loss |
| D | 4,969 | Pending L4 validation with the new loss |

The current AWS MCP returned `Unknown tool` for repeated read-only checks. The SDK fallback reached the login service and the Golden Hour Code `reelgpt-alt` profile's refresh token had expired. Current account admission and on-demand capacity are unverified. The previous public Virginia rates imply about USD 0.53 for a 39-minute L4 Fleet bound with 60 GiB gp3 and one IPv4. Rates and placement require a fresh check once authenticated. No Fleet request or worker resource was created during this assignment. The estimated AWS cost incurred is USD 0.00.

This candidate has insufficient evidence for technical readiness until an L4 runs the full four shapes, passes the equivalence gate and verifies fresh-process recovery. Gradient checkpointing in the backbone remains a separate contingency if the measurements require it. The original common corpus also lacks adequate explicit permission coverage. No E02 training or corpus substitution was attempted.

## Reproduction and tests

The unchanged Gemma lock supplies the CPU and CUDA environments. The regression suite covers masked and padded targets, chunk boundaries, frozen vocabulary parameters and permissions preserving the exact matrix. The G1 checkpoint schema still holds adapter, AdamW and RNG files with checksums. New run contracts bind the selected loss path and reject a mid-run switch.

```sh
uv sync --project experiments/gemma --locked --extra cpu
experiments/gemma/.venv/bin/python -m experiments.gemma.e02.cpu_equivalence LOCAL_EQUIVALENCE_JSON
experiments/gemma/.venv/bin/python -m experiments.gemma.e02.cpu_equivalence NEW_RECOVERY_DIR --recovery
experiments/gemma/.venv/bin/python -m experiments.gemma.e02.head_memory reference LOCAL_REFERENCE_PROFILE_JSON
experiments/gemma/.venv/bin/python -m experiments.gemma.e02.head_memory chunked LOCAL_CHUNKED_PROFILE_JSON
experiments/gemma/.venv/bin/python -m experiments.gemma.e02.prepare_memory PINNED_GEMMA_METADATA NEW_PRIVATE_PAYLOAD
cmp NEW_PRIVATE_PAYLOAD/manifest.json results/gemma/e02-memory/input-manifest.json
```

With AWS credentials restored and one bounded worker authorised, use the existing Fleet launcher in `gemma-e02-memory` mode. The payload contains only the synthetic manifest. The installed GPU image runs the short reference/candidate gate first, then the four full-length shapes, and checks recovery in fresh processes. The private output includes both synthetic checkpoints and their source bindings. Verify `collected/output.sha256` before reporting measured results.
