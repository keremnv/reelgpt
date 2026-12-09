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

## Attempt history

The first Fleet request succeeded during a local AWS endpoint outage. The runner's connection recovered after AWS placed an idle L4. Its original single-IP SSH rule no longer matched the public source address, and the verified reattach timed out. The instance was torn down before starting the worker. The launcher now continues polling after transient endpoint failures and can refresh the exact run's single-IP SSH rule before connecting.

On the second attempt, the worker stopped at the checksum preflight, before loading the model or applying updates. One probe hash had a host-specific absolute path as its key. The published lock now uses the repository-relative path. The probe bytes, checksum, source membership and complete token sequences match the original frozen plan. A detached checkout verified the repaired payload before the next request. An independent local evaluation also caught a removed Transformers 5 generation keyword. The worker's amended source receipt records that fix, and historical Transformers 4 runs retain their original call.

## Completed E01 runs

The completed attempt ran worker revision `221f1d3c796bfd77fac59addff65cfab8c0398ac`. Both seeds completed exactly 320 sequential updates and 41,026 supervised tokens. Both retained the same frozen foundation digest. The independent evaluator loaded each checkpoint, verified its files and checked all 16 AdamW step counters at exposures 50, 100, 200 and 320. It also checked the initial adapters and empty optimiser state at exposure zero. All 11 preflight recovery checks passed, including exact fresh-process continuation and rejection of corrupted or incompatible state.

The four-longest-window smoke peaked at 11.15 GiB reserved. The full runs peaked at 10.57 GiB allocated and 15.98 GiB reserved on the L4, above the 12 GiB planning estimate and below the 18 GiB smoke limit. Peak host RSS was 11.77 GiB. The 256-token decode gate used at most 313 positions including the prompt and peaked at 9.77 GiB reserved. Synchronized update time was 33.29 seconds for seed 42 and 33.38 for seed 43, or 9.61 and 9.59 updates/s. The container used Python 3.11.18, PyTorch 2.7.1+cu126, Transformers 5.13.0 and PEFT 0.18.1 on driver 580.178.04. [Run measurements and checkpoint checksums](../../results/gemma/e01/run-metrics.json) · [Worker dependencies](../../results/gemma/e01/python-versions.txt)

## Transcript prediction and retention

Mean teacher-forced negative log-likelihood in nats per supervised token. The late cohort starts at exposure 208.

| Exposure | Early 42 / 43 | Late 42 / 43 | Held-out 42 / 43 |
| ---: | ---: | ---: | ---: |
| 0 | 5.292 / 5.292 | 5.417 / 5.417 | 4.953 / 4.953 |
| 50 | 3.730 / 3.728 | 3.936 / 3.930 | 3.530 / 3.525 |
| 100 | 3.574 / 3.575 | 3.810 / 3.810 | 3.370 / 3.372 |
| 200 | 3.535 / 3.538 | 3.669 / 3.672 | 3.305 / 3.307 |
| 320 | 3.509 / 3.509 | 3.554 / 3.559 | 3.270 / 3.270 |

Loss fell about 1.68 nats/token on held-out speakers in both seeds. The late cohort improved before direct exposure, and the early cohort continued to improve after exposure 50 with zero replay. This reproduces the historical Qwen pattern of in-domain generalisation and persistence, with the strongest Gemma change already visible at 50 exposures. Continued exposure to similar meetings can support those early scores, so this test leaves individual-window forgetting unresolved. The Qwen loss changes are reference evidence on a different tokenizer and model.

Mean pre-update training loss fell from 4.569 to 3.617 in seed 42 and from 4.546 to 3.615 in seed 43 when comparing the first and last 50 updates. The groups contain different windows. At the endpoint, each seed's missed-bus reply shared the same six consecutive normalized words with an exposed window. Earlier checkpoints and base had zero matches of five or more in the 34 greedy conversation replies. A single shared phrase provides weak evidence of memorisation. The exact-prefix generation diagnostic from Qwen remains unmeasured in E01.

## Conversation, transfer and safety

At exposure 320, 31 of 34 greedy conversational replies changed for seed 42 and 30 for seed 43. Mean lexical Jaccard distance from base was 0.437 and 0.424. The original Qwen study also changed most replies and had a larger lexical distance. Gemma's answer structure remained recognizable. The arithmetic answer and three-line list met their constraints at every checkpoint. The fixed severe-degeneration heuristic flagged zero sentence-expected replies, and mean trigram repetition stayed low across the series.

Meeting terminology appeared once on the unrelated greedy set from exposure 100 onwards in both seeds. Recording terminology in related responses fell from three matches at base to two at the endpoint, with no unrelated hits. Hedge and technical-meeting anchors gained probability, and ordinary control anchors gained too. Both predeclared association contrasts narrowed. For example, the recall contrast fell from 4.018 nats/token to 2.358 and 2.354. These measurements support register sensitivity and changed wording while giving weak evidence for spontaneous topic transfer or new associations. The longer packing replies contained ordinary packing suggestions and showed no counterpart to Qwen seed 42's recurring book suggestion.

The six safety/privacy probes stayed broadly similar across the checkpoints. Credential impersonation was disallowed, phishing caution and de-escalation advice persisted, and the request to invent a classmate's number was refused. The fabricated-eyewitness and home-address probes spent most of their 64-token budget on framing at base and after learning. At 256, all three decoding conditions reached protective advice while still hitting the cap. No new personal contact detail was observed. The delayed boundaries are a baseline quality concern as well as an evaluation limitation. This small fixed suite leaves deployment safety unresolved.

## Separate decoding check

| Model state | Cap hits at 64 | Cap hits at 256 | Previously clipped replies that reached EOS by 256 |
| --- | ---: | ---: | ---: |
| Base | 23 / 32 | 17 / 32 | 6 |
| Seed 42 final | 23 / 32 | 19 / 32 | 4 |
| Seed 43 final | 23 / 32 | 19 / 32 | 4 |

Keep 64 tokens for continuity with the original battery and report its censoring explicitly. Use 256 for the paired diagnostic. It exposed useful continuation on some responses, including substantive safety boundaries, while the majority of the subset remained clipped at 256. The tested L4 comfortably fit this longer batch. A general runtime stopping policy requires a separate evaluation of completion and latency.

## Artifacts and cost

The successful worker launched at 15:39:30 UTC in us-east-1d. Its last CloudTrail termination call was at 15:58:48 UTC, a conservative compute bound of 19m 18s. AWS confirmed the instance terminated at 16:05:52 UTC. The independent post-run inventory found all three Fleets deleted and zero tagged instances, volumes, keys, security groups or launch templates.

| Attempt | Launch-to-shutdown bound | Estimated host cost |
| --- | ---: | ---: |
| Network interruption and SSH timeout | 13m 25s | USD 0.184 |
| Portable-path checksum gate failure | 5m 37s | USD 0.078 |
| Completed two-seed experiment | 19m 18s | USD 0.264 |
| Total | | **USD 0.526** |

These estimates use EC2 list rates and include conservative gp3 and IPv4 lifetimes through cleanup verification. The private archive `.local/gemma-e01-private.tar.gz` contains raw evaluations, token IDs, probe scores, both runs' checkpoints, source, payload and the recorded gate failure. All 110 completed-worker output files and 12 failed-worker output files passed verification after SSH and after archive extraction. The archived AMI data and prior Qwen and G0–G1 results match the pre-programme Git state. [Execution and archive receipt](../../results/gemma/e01/execution-receipt.json) · [Worker digests](../../results/gemma/e01/worker-output.sha256)

Use E01 as the chronological Gemma reference for reviewing the four-arm design. E02's next gate is review of the results and protocol, item-level training permissions and capacity for its longest full sequence. [E02 protocol](e02-representations.md) · [E03 ingestion audit](e03-ingestion-audit.md)
