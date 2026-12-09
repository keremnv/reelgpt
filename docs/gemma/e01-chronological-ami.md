# E01 · Gemma chronological AMI baseline

9 December 2026 · [Decision 0003](../decisions/0003-open-ended-learning.md) · [G0–G1 validation](../gemma-g0-g1.md) · [Historical AMI control](../ami-learning-results.md)

E01 tests how the accepted Gemma foundation changes through the original chronological exposure stream. It uses the earlier 320 AMI training windows and the same 16 held-out windows. Membership, wording and order come from the original archived files, checked against the original manifest. The source is the private transcript research copy of the AMI manual annotations under CC BY 4.0. The historical privacy screening and limits apply. [Original manifest](../../results/ami/input-manifest.json) · [AMI licence and attribution](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml)

## Retokenisation and training gates

| Partition | Windows | Supervised tokens | Input tokens min / median / p95 / max |
| --- | ---: | ---: | --- |
| Training | 320 | 41,026 | 55 / 132 / 177 / 251 |
| Held out | 16 | 2,539 | 116 / 161.5 / 219 / 219 |

Lengths count the BOS and document EOS. BOS is masked and EOS is supervised. Each window is a single unpadded sequence, with zero truncation. The longest training input is `ami-EN2006b-02250` at 251 of 131,072 supported position IDs, or 0.191% of the configured context. The manifest gives the other longest identifiers, source fingerprints and cumulative token counts. The training plan estimates 12 GiB reserved and puts a hard 18 GiB bound on measured long-window and decoding smoke tests on the L4. [Frozen Gemma manifest](../../results/gemma/e01/input-manifest.json)

E01 holds G1's official checkpoint, BF16 foundation, eager training attention, Q/output adapters in text layers 31–34, rank 4, alpha 8, zero dropout and 131,072 trainable FP32 parameters fixed. Each seed starts with an independently initialised adapter with zero contribution. AdamW uses 3e-4, zero weight decay and persistent moments. One raw causal next-token update consumes each window once, in order. Eager training uses deterministic algorithms, disabled TF32 and the fixed cuBLAS workspace. The two seeds are 42 and 43. Checkpoints save adapter, optimiser, RNG and the exact next position at exposures 0, 50, 100, 200 and 320.

The worker first exercises the four longest training windows in original relative order on a separate mechanics adapter. A three-process comparison checks exact continuation after exposure two, verifies frozen foundation weights and exercises the failure cases. Both chronological runs begin only after that gate and a separate base decoding memory check pass. The longest original window stays in both runs.

## Evaluation

Keep the original probe battery, neutral system message, phrase scoring, 64-token greedy and sampled settings. The model-specific changes are the verified Gemma chat template, tokenizer and stop IDs. Both seeds use the same fresh SDPA evaluator with batches of 16. The unchanged foundation is the behavioural baseline. Both exposure-zero checkpoints are independently loaded and checked. Compare the original early, late and held-out transcript cohorts using token-weighted next-token loss and loss past the first 16 tokens. Read ordinary, related and unrelated responses, changes in register and associations, instruction-following, EOS and repetition. Treat safety and privacy as separate reviews.

A separate greedy decoding comparison uses the previously frozen 32-prompt subset at 64 and 256 tokens. Run it on the foundation before adaptation to verify context and memory, then on each final adapter. The longer cap affects evaluation only. Keep private raw generations, tokens and scores alongside the frozen bundle. [Original probes](../../experiments/ami/probes.json) · [Paired subset](../../experiments/ami/reversal/subset.json) · [E01 configuration](../../experiments/gemma/e01/protocol.json)

## Execution

Use the Golden Hour Code account and one on-demand L4 via the existing Virginia Fleet workflow. The job deadline is 33 minutes from the request, retrieval stops at minute 35, guest shutdown is at minute 36 and the Fleet expires at minute 39. The list-rate estimate at the Fleet limit is about USD 0.53 including baseline gp3 and a public IPv4, before cleanup. Preserve the host-key-verified private SSH copy and worker checksums.

```sh
uv sync --project experiments/gemma --locked --extra cpu
experiments/gemma/.venv/bin/python -m experiments.gemma.e01.prepare \
  ORIGINAL_AMI_DIR PINNED_GEMMA_METADATA_DIR .local/gemma-e01-payload \
  .local/gemma-e01-manifest-check.json
cmp .local/gemma-e01-manifest-check.json results/gemma/e01/input-manifest.json
REELGPT_AZ=us-east-1a REELGPT_FALLBACK_AZS='us-east-1d us-east-1c us-east-1f us-east-1b' \
  infra/stage1/run-fleet.sh .local/gemma-e01-payload .local/gemma-e01-run gemma-e01
(cd .local/gemma-e01-run/collected && sha256sum --check output.sha256)
```
