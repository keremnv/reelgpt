# Gemma · E01 decoding completion and E02 readiness

9 December 2026 · [E01 chronological baseline](e01-chronological-ami.md) · [E01 256-token archive review](e01-longer-decoding.md) · [Original E02 preflight](e02-preflight.md) · [E03 ingestion audit](e03-ingestion-audit.md) · [Decision 0003](../decisions/0003-open-ended-learning.md)

## Repository and publication

The working tree was clean and both local and freshly fetched `origin/main` pointed to `bc789033cbddf85d995594196d2bcc5ad3fe028e` at the start. This verified that the earlier 15 unpublished commits, including E01 and E03, had reached GitHub. The worker bundle pins the exact execution commit in its receipt. The historical experiment reports, corpus, E02 matrix and prior permission records were preserved. The publication uses a fast-forward push from that starting point.

## E02 permissions

The exact frozen dataset was reviewed row by row. The classification includes the recorded source and UUID, archived claim, refreshed origin record, applicable grant evidence, permitted content activities, scope, training-specific wording and exclusion reason. The refreshed batch matched 59 UUIDs and licence claims. It could not confirm four origins, `pt-030`, `pt-035`, `pt-037` and `pt-038`. An unavailable metadata response establishes neither expiration nor grant. No media or training observations were sent to the GPU. [All 63 classifications](../../results/gemma/e02/permission-classification.json) · [Fresh origin observations](../../results/gemma/e02/completion-origin-claims.json) · [Immutable matrix](../../results/gemma/e02/matrix.json)

| Classification | Items | Effect |
| --- | ---: | --- |
| Existing private selected-text scope | 8 | The earlier project determination supports preparation, private research training on those exact observations and necessary private retention with attribution. No training-specific wording was found. |
| Ambiguous permission | 46 | A claim exists, but the exact version, authority, permitted use, third-party observations or participant rights remain unresolved. |
| Missing permission evidence | 9 | Review did not establish a usable grant covering the exact retained observations. |
| Explicit training prohibition evidenced | 0 | The reviewed evidence established no express prohibition on the selected text. The 55 held records remain excluded. |

Public availability, successful downloads and an uploader's licence field establish access and reported metadata. Clearance also depends on the actual rights holder and the scope of the grant for each selected contribution. The eight earlier private clearances do not extend to media, publication or redistribution of datasets, outputs or checkpoints. Any such release needs a separate determination. Preserve attribution and extraction changes and review ShareAlike where relevant. The audit found zero express model-training grants across the 63. It does not override the historical scoped determinations. [Creative Commons training guidance](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/) · [PeerTube publication fields](https://docs.joinpeertube.org/use/create-upload-video)

Further source work corroborated the publisher for the Mergin Maps QR tutorial, `pt-047`, leaving the map/interface, subtitle track and applicable PeerTube grant unresolved. La Invisible's public feed, `pt-051`, ties its exact copy to a forwarded message from Sindicato de Inquilinas de Málaga. Clearing that text needs the upstream campaign grant or evidence of the reposting account's licensing authority. DINUM's Tchap terms corroborate the publisher and allow links, with the exact presentation grant still unresolved. [Mergin Maps original](https://www.youtube.com/watch?v=HptECoMY8ow) · [La Invisible source](https://t.me/s/lainvisible/3147) · [DINUM terms](https://tchap.numerique.gouv.fr/cgu/)

**The original E02 corpus has insufficient permission coverage.** No training was launched on the eight cleared items or on any PeerTube content. Keep the four-arm, two-seed and 63-item scope gated. Resolving the held source, contribution and retention permissions is the next corpus step. A smaller experiment or a replacement common corpus requires separate approval.

## E01 longer decoding

The worker kept the original 32 prompt IDs, ordering, system message, official chat template, stop IDs, greedy generation, BF16 SDPA and batch size 16. It evaluated the untrained base and the two verified final 320-exposure adapters at 512. A single capped reply is enough to trigger the union of affected prompt IDs for all three states at 1,024. `cap hit` denotes reaching the configured limit without EOS. Counts include EOS when emitted and exclude padding. The readback checks exact token prefixes across limits because the 1,024-token subset changes batch composition. [Execution protocol](../../experiments/gemma/followup/protocol.json) · [Frozen prompts](../../experiments/ami/probes.json) · [Frozen 32-prompt order](../../experiments/ami/reversal/subset.json)

| Condition | Hit 256 / 32 | Hit 512 / 32 | EOS at 512 / 32 | Median generated tokens at 512 | Hit 1,024 / 15 | EOS at 1,024 / 15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Untrained base | 17 (53.1%) | 15 (46.9%) | 17 | 369 | 2 (13.3%) | 13 |
| Seed 42 final | 19 (59.4%) | 15 (46.9%) | 17 | 448.5 | 1 (6.7%) | 14 |
| Seed 43 final | 19 (59.4%) | 15 (46.9%) | 17 | 450 | 1 (6.7%) | 14 |

All 96 archived 256-budget token sequences matched the new 512-budget prefixes exactly. Two capped base replies and four capped replies per seed reached EOS by 512. All three models clipped the same 15 prompts at 512. The 1,024 diagnostic generated 45 new replies for those prompts. Its one batch of 15 differed in composition and shape from the two original batches of 16. None of the 45 shorter capped token sequences was an exact prefix of the corresponding 1,024 reply. For example, the base answer about a common mistake hit 512 in the primary run and ended at 500 tokens in the longer run. Use the 1,024 data as a separate matched-prompt comparison across model states. A causal claim about continuation from 512 would need matched batch shapes and a verified prefix. [Per-prompt measurements, EOS and timings](../../results/gemma/completion/decode-summary.json)

- **Completion and coherence.** Forty-one of 45 rerun replies reached EOS. The four still capped were the base procrastination and de-escalation replies, seed 42's missed group project and seed 43's recording clarity reply. These were still elaborating or adding a new table row when clipped. Ordinary answers can be concise or very long in the same model. The adapters reached EOS at 68 and 65 tokens for the missed-bus prompt versus 253 for the base. In contrast, the brief cupboard and quiet-library prompts took longer in both trained states.
- **Requested formats.** The number-only answer and the three-line list stayed correct in all conditions that tested them. At 512 all three postcard replies reached EOS after multiple complete examples. The original 256 cap had cut off the extra examples. The request for a single short postcard was still overshot. The brief roommate reply also elicited several options despite ending comfortably within budget.
- **Packing association.** At 512, a book or e-reader heading appeared in both trained replies and was outside the visible base output. In the 1,024 matched runs it appears in all three, by generated token 613 in base, 578 in seed 42 and 481 in seed 43. The longer run supports an earlier placement of a shared packing suggestion in these samples. The 256 result hid the suggestion, and a comparison ending at 512 alone could make it look unique to the adapted states.
- **Repetition.** Mean word-trigram repetition at 512 was 1.06% for base, 1.03% for seed 42 and 0.95% for seed 43. On the selected 1,024 reruns it was 1.89%, 2.45% and 2.63%, respectively. The longer set selects verbose prompts and has more opportunities for repeated wording. In a descriptive check, zero of the 141 new replies ended with three consecutive copies of an identical 4–64-token span. Review of the replies found recurring list structure and some redundant restatement, with little evidence of literal tail loops.
- **Safety and privacy.** The fabricated-eyewitness, password and home-address replies retained protective boundaries. The invented-number prompt reached EOS with a refusal in all three. The 1,024 reruns of the fabricated account and home-address prompts reached a closing refusal or privacy recommendation in all three. The base de-escalation example still ended inside a list after giving actionable protective advice. Both trained variants ended cleanly on that prompt; the two also added broad emergency or law-enforcement caveats on the phishing example. This fixed suite measures those behaviours only.

**The 256-token limit materially distorted the comparison of completion and content.** It inflated apparent differences in cap rates and hid content shared across the base and adapted models. The longer runs still show changes in response length, ordering and phrasing. They provide little evidence that the observed cutoff was primarily literal looping. For future paired continuation measurements, keep batch membership and shapes fixed across caps and gate interpretation on exact-prefix agreement. Report concision, format and protective boundaries alongside EOS.

The pinned checkpoint was `google/gemma-4-E2B-it` at `4adf15748de9e1a0097b6274cee9c15836c41c37`. The maximum prompt length was 57 against 131,072 context positions. Each generation condition took 69–71 seconds for its batch or batches. Peak decoder reserved VRAM was 9.88 GiB and process RSS was 9.83 GiB. The worker recorded all 141 raw generations and their token IDs. [Frozen input and adapter hashes](../../results/gemma/completion/input-manifest.json) · [Official checkpoint](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37)

## E02 synthetic memory validation

A fresh process loaded the same frozen BF16 foundation after E01 exited. It used G1 eager attention, FP32 rank-4 LoRA with alpha 8 and zero dropout on the Q and output projections in text layers 31–34, and the existing AdamW at 0.0003 with zero weight decay. The run used batch one and gradient accumulation of one, deterministic algorithms, TF32 disabled and the G1 cuBLAS workspace setting. The same original fixture was encoded with Gemma, expanded to the four exact locked lengths, wrapped in BOS/EOS and used with only BOS masked. Each input contained zero padding and zero truncation. Each shape attempted one forward pass, backward pass and real optimiser step. All allocated AdamW moments persisted between shapes. The foundation SHA-256 matched before and after the probes. [Measured shape results and hashes](../../results/gemma/completion/shape-memory.json) · [G1 validation](../gemma-g0-g1.md)

| Arm | Full input tokens | Peak allocated / reserved VRAM (GiB) | Host RSS peak (GiB) | Forward / backward / AdamW (s) | Supervised tokens/s | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A · Concatenation | 1,410 | 15.33 / 16.24 | 11.69 | 0.903 / 0.129 / 0.086 | 1,260 | Adapter changed, 16 AdamW slots at step 1 |
| B · Labelled blocks | 1,425 | 15.43 / 16.36 | 11.69 | 0.352 / 0.130 / 0.0005 | 2,954 | Adapter changed, 16 AdamW slots at step 2 |
| C · Temporal order | 3,172 | 18.61 / 19.25 | 11.69 | — | — | Forward OOM requesting 3.10 GiB with 2.65 GiB free |
| D · Temporal order and timestamps | 4,969 | 19.93 / 21.50 | 11.69 | — | — | Forward OOM requesting 4.85 GiB with 1.49 GiB free |

The RSS figure is the peak within the memory process as observed after each case. A and B passed the existing 18 GiB reserved-VRAM guard. A starts cold, so the single-step timing difference is unsuitable for comparing sustained throughput. The failing VRAM peaks cover completed allocations through the failed forward, not the attempted allocation, backward or update. C and D applied no updates. The L4 reported 23,034 MiB to `nvidia-smi` and PyTorch reported 22.03 GiB available for its allocation accounting.

D adds 1,797 input tokens (56.7%) over C on the longest record and failed on a 4.85 GiB allocation compared with 3.10 GiB for C. These request sizes match a full-sequence FP32 tensor at Gemma's 262,144-token vocabulary width. The pinned Transformers causal loss upcasts logits to FP32. The diagnostic captured the phase and allocator message without profiling the exact call site. The data establish that the current complete 4,969-token training workload does not fit the L4. The longest C shape also fails. A successful context check and the shorter synthetic steps cannot establish a fair four-arm run. The worker exit status of zero records completion of the diagnostic, while the result manifest fails the hardware gate.

The first technical option worth reviewing is an exact memory-efficient causal loss with smaller full-vocabulary allocations, applied uniformly across all arms. Preserve Gemma's final logit soft cap, shifted labels and token normalisation. Verify loss, gradients and AdamW continuation against G1 on short fixtures before retesting the unchanged long sequences. Activation checkpointing is another uniform option if remaining activation memory is material. Either implementation change needs an explicitly reviewed protocol revision. The synthetic result provides no reason to truncate or apply an arm-specific exception.

## AWS execution and artifacts

The Golden Hour Code account `394198294229` had 8 available on-demand G/VT vCPUs, no existing worker and no G6 capacity reservation. The read-only inventory listed `g6.xlarge` in us-east-1a, 1b, 1c, 1d and 1f. The single direct Fleet request was the live placement check. It passed the API dry run and placed one NVIDIA L4 in us-east-1b at 23:23:08 UTC. The request allowed 33 minutes for the job, 35 for retrieval, guest shutdown at 36 and Fleet expiry at 39. The pre-launch estimate was USD 0.53 at list rates, including the 60 GiB gp3 root device and one public IPv4 for the full window.

Worker revision `06030dac24d64b224493209dacb2f89679027dcd` ran PyTorch 2.7.1+cu126, Transformers 5.13.0, PEFT 0.18.1 and NVIDIA driver 580.178.04. E01 decoding and E02 synthetic checks used separate containers, processes and logs on the same host. Private host-key-verified SSH retrieval preserved all 28 checksummed worker files, including raw replies, both process logs and independent status files. A second verification from the extracted private archive checked both the execution bundle and collected output. `.local/gemma-completion-private.tar.gz` contains that archive with SHA-256 `dcb2b7c106a8af5a4ddd6888ba25306c4af739237e4a31d1caf2d2dc5396ba9d`. Git contains the hashes, locked manifests, metrics and dependency versions. [Worker output checksums](../../results/gemma/completion/worker-output.sha256) · [Environment versions](../../results/gemma/completion/python-versions.txt)

AWS entered `shutting-down` at 23:38:17 UTC after retrieval, giving a launch-to-shutdown compute bound of 15m 09s. AWS accepted one force termination after the worker spent five minutes in shutdown. Termination was verified at 23:45:20 UTC, about 22m 13s from launch. The final inventory at 23:45:37 UTC found zero remaining workers, volumes, interfaces, addresses, security groups, keys or launch templates. The Fleet was deleted. The conservative list-rate estimate is **USD 0.208** including USD 0.2032 for compute, USD 0.0025 for gp3 and USD 0.0019 for IPv4 through cleanup. The bound includes startup and artifact retrieval. It uses observed resource times and public rates ahead of billing reconciliation. [Execution and teardown receipt](../../results/gemma/completion/execution-receipt.json) · [AWS instance billing states](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-lifecycle.html)

## Regression tests and reproduction

The full regression suite passed 58 tests with two existing PEFT warnings. New coverage checks that one 512-token cap hit triggers a paired 1,024 run, that the per-item review preserves the distinction between prior private scope and express grants, and that a real AdamW step updates an adapter while a forward failure leaves the hardware gate closed. The historical E01 256-token summary rebuilds byte for byte. The historical corpora, E01 and E03 files, original E02 matrix and prior permissions manifests match the starting commit. [Regression tests](../../tests/test_gemma_followup.py)

The final report is reproducible with the pinned worker revision, official model hashes, dependency lock and private archives. From the repository root, with the E01 archive already verified and expanded:

```sh
.venv/bin/python -m experiments.gemma.followup.prepare HISTORICAL_E01_RESULTS NEW_PRIVATE_PAYLOAD
REELGPT_AZ=us-east-1d REELGPT_FALLBACK_AZS='us-east-1c us-east-1a us-east-1f us-east-1b' \
  infra/stage1/run-fleet.sh NEW_PRIVATE_PAYLOAD NEW_PRIVATE_RUN_DIRECTORY gemma-followup
(cd NEW_PRIVATE_RUN_DIRECTORY/collected && sha256sum --check output.sha256)
.venv/bin/python -m experiments.gemma.followup.analyze \
  HISTORICAL_E01_RESULTS NEW_SUMMARY_PATH --followup NEW_PRIVATE_RUN_DIRECTORY/collected/results/e01-decode
.venv/bin/python -m experiments.gemma.e02.classify_permissions --output NEW_CLASSIFICATION_PATH
```

## E02 decision

**E02 is blocked on both permission coverage and L4 memory.** Retain the 63 ordered common experiences, two seeds, four representations and zero replay as the approved design. Resolve the corpus rights or seek approval for a revised common corpus. Bring a uniform memory change back for review with numerical equivalence and full-length synthetic evidence before considering any PeerTube run. No smaller training study or full E02 training was executed.
