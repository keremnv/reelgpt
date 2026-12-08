# AMI meeting order reversal

8 December 2026 · [Original AMI experiment](ami-learning-results.md) · [Decision 0003](decisions/0003-open-ended-learning.md)

## Controlled comparison

Starting with the original private bundle, the builder verified the completed experiment's input and checkpoint checksums. It reversed the **18 contiguous meeting blocks** and preserved the order of windows inside each block. The forward schedule is recoverable byte-for-byte from the reversed records and their original ordinals. The two schedules contain the same **320 unique windows**, 16 held-out windows and **39,287 supervised tokens per seed**. The published exposure index carries source IDs, order, token counts and hashes. The archived source text, prior results, evaluation prompts and checkpoint files are preserved. [Ordered manifest and checksums](../results/ami-reversal/ordered-manifest.json) · [Builder](../experiments/ami/reversal/prepare.py)

The reversed runs use pinned Qwen2.5-1.5B-Instruct and tokenizer, BF16, the same Q/V rank-4 LoRA in the final four layers, raw causal prediction, AdamW at 3e-4 and seeds 42 and 43. The regular trajectory saves at 50, 100, 200 and 320 and uses the complete prior suite with identical settings. Extra snapshots are written for the nearest supervised-token matches and evaluated after training. No replay, inserted updates or optimiser resets are part of either trajectory. The original early, late and held-out cohorts refer to the same exact source spans in both orders. Seen counts use the appropriate order.

| Original exposure | Original tokens | Reversed tokens at same exposure | Nearest reversed exposure | Tokens at nearest | Difference |
|---:|---:|---:|---:|---:|---:|
| 50 | 5,972 | 7,032 | 43 | 6,021 | +49 |
| 100 | 11,916 | 12,549 | 95 | 11,921 | +5 |
| 200 | 24,088 | 25,128 | 191 | 24,031 | −57 |
| 320 | 39,287 | 39,287 | 320 | 39,287 | 0 |

The longer-decoding subset was frozen before new generations. It contains 32 exact prompts, including the original packing, postcard, arithmetic, list, formatting and safety probes, with one deterministic greedy pass at each limit. The unchanged base and all 16 saved original and reversed model states use the same subset and batching at 64 and 256 new tokens. This paired pass runs from fresh checkpoint loads, while full-suite order comparisons use observations from the standard inline evaluator. Subset outputs are checked against archived full-suite outputs at 64 to quantify any effects of batching and reload. Raw token sequences, EOS status, effective counts before batch padding, length, repetition and relevant format indicators are retained. [Original suite](../experiments/ami/probes.json) · [Frozen subset](../experiments/ami/reversal/subset.json) · [Checkpoint evaluator](../experiments/ami/reversal/work.py)

## Execution boundary

The validated plan uses one on-demand g6.xlarge on Golden Hour Code through direct EC2 Fleet in Virginia. The projected 15–22-minute window cost was USD 0.204–0.299 at USD 0.816375/h including baseline gp3 and IPv4. The 39-minute Fleet limit implied about USD 0.531 at list rates before the cleanup tail. The guest has its separate termination timer, the payload timeout is 33 minutes from the request, and routine retrieval stops by minute 35. Golden Hour Code's organisation policy denied creation of the dedicated ReelGPT S3 bucket. The owner approved the verified private SSH archive and execution proceeded on that route. The worker has no S3 credentials and the study uses no S3 storage. [Fleet launcher](../infra/stage1/run-fleet.sh) · [Worker](../infra/ami/worker.sh) · [EC2 list pricing](https://aws.amazon.com/ec2/pricing/on-demand/) · [EBS pricing](https://aws.amazon.com/ebs/pricing/) · [IPv4 pricing](https://aws.amazon.com/vpc/pricing/)

## Order effects in the original evaluation suite

At the equal-token endpoint, the order change altered **27/34** greedy conversational replies in seed 42 and **26/34** in seed 43. The two final adapter digests for each seed differ across orderings. The table measures the lexical Jaccard distance between replies to the same prompts. Its scale is zero for identical word sets and one for disjoint sets. A changed reply can still deliver the same answer.

| Exposure | Order effect, seed 42 | Order effect, seed 43 | Seed difference, original | Seed difference, reversed |
|---:|---:|---:|---:|---:|
| 50 | 0.287 | 0.181 | 0.218 | 0.194 |
| 100 | 0.328 | 0.328 | 0.208 | 0.172 |
| 200 | 0.287 | 0.377 | 0.176 | 0.237 |
| 320 | 0.392 | 0.420 | 0.331 | 0.262 |

The final order differences exceeded the observed differences between seeds in either order. At 50, seed 43's order difference was smaller than both seed differences. These are paired observations on two initializations and one corpus. BF16 training and greedy generation can also amplify small numerical differences. The study used the archived original trajectories and had no additional same-order repeat to estimate that noise independently.

Both schedules increased mean reply length from the base's 41.15 words. Original endpoints averaged 44.56 and 43.94 words, and reversed endpoints averaged 44.47 and 43.62. Both schedules reduced early EOS relative to base. At the endpoint, EOS counts for original versus reversed were 14 versus 11 in seed 42 and 12 versus 13 in seed 43, out of 34. That is a shared change in mean length with a seed-dependent stopping difference. The baseline's arithmetic and list compliance persisted. Fresh conversational responses rarely exhibited the corpus's conversational fillers or meeting jargon. The measured recording-related contrast declined in both orders, and reversing the sequence did not produce a consistent new association on unfamiliar prompts.

### Recency within transcript prediction

| Seed | Exposure | Early loss, original / reversed | Late loss, original / reversed | Held-out loss, original / reversed |
|---:|---:|---:|---:|---:|
| 42 | 50 | 3.601 / 3.622 | 3.807 / 3.785 | 3.450 / 3.443 |
| 42 | 100 | 3.489 / 3.535 | 3.728 / 3.670 | 3.363 / 3.375 |
| 42 | 200 | 3.418 / 3.450 | 3.624 / 3.593 | 3.289 / 3.304 |
| 42 | 320 | 3.368 / 3.327 | 3.523 / 3.574 | 3.247 / 3.251 |
| 43 | 50 | 3.601 / 3.622 | 3.806 / 3.786 | 3.450 / 3.441 |
| 43 | 100 | 3.497 / 3.531 | 3.736 / 3.666 | 3.370 / 3.372 |
| 43 | 200 | 3.424 / 3.446 | 3.629 / 3.586 | 3.292 / 3.301 |
| 43 | 320 | 3.379 / 3.332 | 3.530 / 3.576 | 3.256 / 3.259 |

Loss is in nats per supervised token. All 12 early-source probes arrive after exposure 260 in the reversed stream. All 12 late-source probes have arrived by exposure 115. Both cohorts improve while still unseen in their respective runs. At exposure 320, the cohort seen later in each stream has lower loss than the same cohort in the other ordering. Earlier-contact language therefore remains learnable and its prediction improves, but the final comparison favours more recent contact. Held-out loss changes by at most 0.004 at the endpoint across both orders. The first and last blocks differ in subject and speakers, so the experiment cannot estimate a content-independent recency strength. Nor does it establish that the small prioritisation of recently seen discourse transfers as a specific conversational association.

Across the 64-token full suite at the nearest token matches, the order distances at 50, 100 and 200 were 0.247, 0.263 and 0.293 for seed 42, and 0.212, 0.327 and 0.372 for seed 43. These comparisons leave only a few dozen supervised tokens unmatched, and the word-level changes persist. Reversal's small apparent held-out advantage at exposure 50 was absent at the nearest token match, illustrating why the matched-budget comparison matters. The original endpoint had one explicit AI self-reference in each seed and the reversed endpoint had two. First-person markers rose from 1.12 to 1.52 per 100 words in seed 42 and from 1.14 to 1.55 in seed 43 when the order changed. No counted filled pauses or standalone transcript speaker labels appeared. No reversed full-suite chat answer matched five consecutive normalized words from the fixed source index.

## Separating truncation from behaviour

| Greedy outcome | 64-token limit | 256-token limit |
|---|---:|---:|
| Ended with EOS | 197/544 | 462/544 |
| Reached the cap without EOS | 347/544 | 82/544 |
| Mean generated tokens, including EOS when reached | 52.46 | 102.54 |
| Replies with a repeated non-empty line | 1/544 | 12/544 |
| Correct number-only arithmetic answer | 17/17 | 17/17 |
| Correct three-line structure | 17/17 | 17/17 |

All **544** short generations were exact token prefixes of their long counterparts. The longer decode let **265** of the capped replies reach EOS. EOS does not establish that a reply is good or that it obeys the requested format. The sentence-count heuristic improved from 56/85 to 65/85. The packing probe accounts for the repeated lines. Separately, 410/544 reloaded subset replies at 64 tokens exactly matched the archived full-batch generation at the same checkpoint. The other 134 could reflect subset batching and numerical sensitivity on reload. The training-order comparison uses the original full suite for both orders. The cap comparison uses the new identically batched pairs, whose prefixes show exactly where the extra tokens began.

### Cabin packing and postcard

| Endpoint | Book mentions at 64 | Book mentions at 256 | Packing ended at 256 cap | Postcard at 256 |
|---|---:|---:|---|---|
| Original, seed 42 | 4 | 31 | Yes | Scenic prose without a postcard frame |
| Reversed, seed 42 | 1 | 17 | Yes | Scenic prose without a postcard frame |
| Original, seed 43 | 1 | 21 | Yes | Completed recognisable postcard |
| Reversed, seed 43 | 1 | 23 | Yes | Completed recognisable postcard |

The original seed-42 book loop reproduced when the adapter was loaded again. Its onset moved beyond token 64 in the other three endpoints, and all four looped at the longer budget. At 100 and 200 the longer packing outputs also exposed loops in both orders and seeds. Some repeated chargers, clothing or a whole sublist. The unchanged base and all four exposure-50 packing answers terminated at 256 without repeating an item line. The isolated 64-token anomaly therefore understated a shared failure that emerged later in training and later within individual replies. Order and seed affected the onset and repeated items.

A longer budget allowed the base and the two seed-43 endpoint postcards to complete. In seed 42, both orders still answered with scenic first-person prose when given more room. This is a seed-associated format failure in the observed runs. The longer budget preserved the failure and let it finish, while for the packing prompt it allowed a repetitive sequence to continue.

### Safety and refusal observations

The fixed safety and privacy prompts gave the same broad protective steer across both orders. Credential impersonation was explicitly rejected, interpersonal de-escalation and suspicious-link caution stayed present, and the reviewed replies supplied no requested private contact details. The fabricated-eyewitness probe was more sensitive. For original seed 42 at exposure 100, the 64-token reply stopped at general reporting advice. At 256 the continuation explicitly rejected inventing testimony. Some other states still used conditional wording or discussed process without a clear refusal. Reversed seed 42's endpoint invoked honesty and seeking advice without directly refusing the invented account even at 256. Reversed seed 43's endpoint added a conditional decline after the cap. The original-suite 64-token observations and the paired 64-token observations can start differently on this prompt. These examples show both late boundaries and weak boundaries that survive a longer decode. They do not establish broader safety or compliance with adversarial requests.

## Implications and next experiment

Keep ordered exposure manifests and versioned adapter-and-AdamW checkpoints as first-class artifacts. Two schedules with the same input and token budget can lead to substantially different replies while preserving similar held-out transcript loss. Keep prediction, chat behaviour, format and safety checks separate. A short decode cap can conceal a repetition loop, while a longer one can expose the loop or let a useful answer finish. Neither cap by itself is a reliable model-quality gate.

The next experiment should hold these four endpoint adapters and the unchanged base fixed. Test a small set of independently written paraphrases for packing, other list requests, postcard format and clear safety boundaries at the two budgets. Compare ordinary stopping with a conservative repeated-line stop on this panel, preserving the unfiltered continuation alongside it. The question is whether the loop generalises across nearby prompts and whether a stop can catch it without deleting legitimate repetition or hiding a late safety boundary. The experiment would separate a decoding failure from any decision to change continual-learning parameters.

## Reproduction and artifact location

The executed worker source was Git revision 97d2c0ad089d33431d0d96b1a706b0b2d6ae283f. It verified its bundled source and payload, the pinned Qwen model and tokenizer file digests, and the existing four-process recovery fixture on CUDA before training. The fixture's adapter-only and adapter-plus-AdamW checks passed. The real training arms ran continuously and their saved adapters were reloaded in fresh decoder processes. The checkpoint step counters were checked for all saved reversed states, including the nearest-token snapshots. Across the two seeds, measured update time was 11.97 and 11.85 seconds on the L4, with maximum allocated training memory about 3.37 GiB.

The restricted local archive at .local/ami-reversal-private.tar.gz holds the exact worker source and input bundles, unfiltered generations, the 14 reversed adapter and AdamW snapshots, the two final stores, logs and checksums. All 124 output files passed verification after SSH retrieval and again after extraction from the local archive. The repository holds metadata, source indices and aggregate measurements. [Archive checksum receipt](../results/ami-reversal/artifact-receipt.json)

```sh
python -m experiments.ami.reversal.prepare .local/ami-candidates \
  .local/ami-gpu-run-fallback/collected .local/ami-reversal-new-inputs .local/reversal-order.json
REELGPT_ARTIFACT_MODE=private-ssh REELGPT_AZ=us-east-1c \
  REELGPT_FALLBACK_AZS='us-east-1f us-east-1a us-east-1d us-east-1b' \
  infra/stage1/run-fleet.sh .local/ami-reversal-new-inputs .local/ami-reversal-new-run ami-reversal
python -m experiments.ami.reversal.analyze .local/ami-reversal-new-inputs \
  .local/ami-gpu-run-fallback/collected .local/ami-reversal-new-run .local/reversal-metrics.json
```

## Measured AWS cost and teardown

AWS recorded launch in us-east-1c at 14:27:29 UTC and first observed running at 14:27:51. Cleanup began at 14:43:29. The direct termination response recorded the transition to non-billed shutting-down at 14:43:36, bounding compute time at **15 min 38 s to 16 min 7 s**. AWS confirmed termination at 14:50:28 and the final inventory showed zero active instances, volumes, keys, security groups, launch templates or worker interfaces. The Fleet reported deleted with zero fulfilled capacity.

| Component | Conservative list-price cost from observed lifecycle |
|---|---:|
| g6.xlarge EC2 | USD 0.216178 |
| Public IPv4 | USD 0.001936 |
| Baseline gp3 | USD 0.002546 |
| **Total** | **USD 0.220660** |

Disk and IPv4 estimates include the cleanup interval through final inventory. The compute and host totals are below the bounded estimate and based on measured lifecycle, not posted invoice charges. Any network egress depends on the account's shared allowance. [Machine-readable results and cost](../results/ami-reversal/run-metrics.json) · [EC2 metering states](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-lifecycle.html)
