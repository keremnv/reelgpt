# Stage B.3 · Does adapting attention help the pet?

14 December 2026 · Completed 15 December 2026. [Results and limits](open-video-stage-b3-results.md)

## Decision

Can a pet keep experience-dependent conversational choices when only its upper MLPs learn? The frozen foundation still uses attention in both conditions. This experiment tests the practical benefit of adding Q/O adapters at fixed MLP rank. The parameter counts differ, so it cannot distinguish attention placement from extra capacity.

| Arm | Text layers 15–34 | Modules | Trainable parameters | Estimated resumable state |
|---|---|---:|---:|---:|
| B5m | MLP gate, up, down | 60 | 3,317,760 | 38.0 MiB |
| B5u | Same MLPs plus attention Q/O | 100 | 3,956,736 | 45.3 MiB |

Estimates allow 12 bytes per parameter for FP32 adapter and two AdamW moments, excluding metadata. [B.2](open-video-stage-b2-results.md) supplies historical controls. On the two fresh Sci/Tech runs, B5a took 21.01–21.03 seconds of updates and B5b took 69.30–69.38 seconds. Batched evaluation took about 1.62 times as long for B5b. Neither measurement estimates live chat latency.

## Locked comparison

- Use the pinned Gemma 4 E2B IT, B.2 token sequences, retention probes, AMI holdout, single-turn and four-turn batteries and decoding settings. Keep raw next-token loss, persistent AdamW, learning rate 0.0003, zero weight decay, rank 4, alpha 8, zero dropout, gradient checkpointing and no replay.
- Cross Food and Sci/Tech with seeds 42 and 43. Each worker trains both arms from scratch, reversing arm order for seed 43. Eight trajectories each consume 64 experiences. Save at 0, 32, 48 and 64 and evaluate at 32 and 64. Use the B.2 frozen base for comparison after parity checks.
- Require the locked foundation, exact trainable scopes, zero initial contribution, finite updates and checkpoint verification. Check that B5m attention update magnitude stays zero. Withhold selection on a missing cell or failed integrity check.

## Review before selection

1. Blind the 16 states and compare spontaneous topics and analogies, continuation after distraction, synthesis, coherence, repetition and instruction following. Record examples and counterexamples before revealing arms.
2. At 64, report the B.2 multi-turn and single-turn thematic lexical differences and retention loss separation by seed and pooled. Inspect both themes separately for one-sided drift. Compare changes since 32, reply lengths, repeated trigrams, instruction checks, AMI loss, overlap, peak memory, timings and checkpoint bytes. Thematic word counts alone can reward verbosity.
3. Prefer B5m if both seeds retain meaningful topic differentiation across both themes and blind review reveals no consistent conversational loss. Prefer B5u if Q/O adds reproducible conversational value across seeds and themes without coherence regressions. If results disagree, report uncertainty and keep the reference. Compare against historical B5a and B5b before choosing a provisional pet. Two seeds cannot establish equivalence or generalise to new exposure orders.

## Reproduction

Run `python -m experiments.open_video.stage_b3` from the project environment with the private B.2 w4 payload under `.local/open-video/`. The [builder](../experiments/open_video/stage_b3.py) pins the original manifest and copies only the three inputs into each worker's source directory. Run `python -m pytest -q tests/test_open_video_stage_b3.py` with the cached tokenizer. The [shared runner](../experiments/open_video/stage_b2_run.py) validates the source again on GPU.

The fleet packages Git HEAD. Use a revision containing the runner and dispatch changes. For each of food-s42, food-s43, scitech-s42 and scitech-s43, use the existing short B.2 fleet window with the corresponding private B.3 payload and a fresh run directory. Verify termination and artifact hashes per worker. Four 118-minute guest windows at the previous $0.8208/hour rate total about $6.46 of compute. Check the rate and elapsed spend before launch or retry. The approved aggregate AWS compute ceiling is $10. Keep replies, payloads and checkpoints private.

## Execution log · 14 December 2026

The first Sci/Tech seed 42 worker ran revision `cc8f363`. Both arms completed 64 updates. Private training reports retrieved before the connection failed showed 56.40 seconds for B5m and 58.92 seconds for B5u. Their final attention update norms were 0 and 2.134867, respectively. The worker reached evaluation, but the host lost network access and did not retrieve the required generations, final checkpoints or complete artifact checksums. Treat the training reports as provisional diagnostics only. A separate missing completion label was fixed in `1cdf135`.

Six additional fleet requests obtained no instances. Both g6.xlarge and g6.2xlarge reported capacity shortages across the five eligible us-east-1 zones. After cleanup the seven attempt tags had zero instances, volumes, security groups, launch templates or keys. At $0.8048/hour, reserving the full 138-minute fleet window for the single launched worker gives a conservative compute estimate of $1.86 rounded up. Actual billing was not verified. Count this against the original $10 ceiling.

The successful retry used four sequential g6.xlarge workers. For reproduction, run all four pairs sequentially with fresh run directories and the same locked payloads. Use a stable host for SSH collection. Prefer g6.xlarge. The optional `REELGPT_L4_TYPE=g6.2xlarge` uses the same GPU with a higher hourly rate. Keep the instance type constant across completed pairs. After verified collection, run `python -m experiments.open_video.stage_b3_analyze --phase blind`, record observations, then rerun with `--phase full`. The generated receipt covers completed workers only. Include interrupted attempts in the overall budget.
