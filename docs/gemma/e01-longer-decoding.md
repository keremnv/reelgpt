# E01 · Longer decoding follow-up

9 December 2026 · [E01 results](e01-chronological-ami.md) · [Decision 0003](../decisions/0003-open-ended-learning.md) · [E02 preflight](e02-preflight.md)

**The 256-token cap materially censored the E01 behavioural evidence.** At that cap, 17 of 32 base replies and 19 of 32 replies in each trained seed ended without EOS. The archived text shows coherent answers still developing, including cut-off lists and unfinished postcard options. AWS could not place the L4 for this follow-up. The 512- and conditional 1,024-token runs remain unmeasured, including where the replies would naturally stop and whether longer decoding would reveal late loops.

## Repository and inputs

The fetch returned `origin/main` at `426f02ddaaa7a5fb75ff56f8abdc6411eecb5562`. The local branch was `main` at `c0d2b83ca1d63058f28c99750e2bcf2a392b39b9`, 13 commits ahead of the fetched remote with no divergent remote commits. This accounts for the older connected repository view. Local ancestry includes the E01 run, the E02 matrix and the E03 changes at `8ebea3b`. The E03 regression cases for asymmetric containment and combining-mark filtering are in `tests/test_ingest.py` and the historical representation checks are in `tests/test_gemma_e02.py`. [E01 run manifest](../../results/gemma/e01/input-manifest.json) · [E01 checkpoint checksums](../../results/gemma/e01/run-metrics.json) · [E02 matrix](../../results/gemma/e02/matrix.json) · [E03 report](e03-ingestion-audit.md)

The raw evaluation and both final E01 checkpoints are in the existing access-limited archive `.local/gemma-e01-private.tar.gz`, SHA-256 `a29f40cab02353938440c89603abd82af3ba6c7a589e09539e206e2ae9ba46e1`. All 110 expanded worker files verified against the original checksums. The historical paired data are in `results/decode-gate.json` under `base` and `results/evaluation/seed-{42,43}-long.json` in that archive. The two adapters were taken from the verified `results/seed-{42,43}/step-320/` checkpoints. Optimiser and RNG files were checked before packaging. The evaluation payload needs only the adapter, adapter configuration and checkpoint manifest from each seed. It contains no raw AMI or PeerTube inputs. Its manifest SHA-256 is `c4ab74999d2abec7c968f1f66da4e14290ddb7ddf288fd43fc80bf47abf812cd`. [Archive receipt](../../results/gemma/e01/execution-receipt.json) · [Output checksums](../../results/gemma/e01/worker-output.sha256)

## What the archived replies show

The review pairs the exact original 32 prompts and original greedy settings. Generated-token counts include EOS when present and exclude batch padding. All 96 shorter token sequences match their corresponding 256-token prefixes exactly, including EOS where it was already reached. The comparison therefore directly observes continuations beyond 64 tokens. The table's repetition measure is the mean fraction of repeated word trigrams in the visible 256-token replies. [Per-prompt measurements](../../results/gemma/e01-followup/archived-decode-summary.json) · [Frozen prompts](../../experiments/ami/probes.json) · [Frozen subset order](../../experiments/ami/reversal/subset.json)

| Model | 64-token cap hits | 256-token cap hits | EOS by 256 | Reached EOS between caps | Mean word-trigram repetition at 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen base | 23/32 (71.9%) | 17/32 (53.1%) | 15/32 | 6 | 0.66% |
| Seed 42 final | 23/32 (71.9%) | 19/32 (59.4%) | 13/32 | 4 | 0.53% |
| Seed 43 final | 23/32 (71.9%) | 19/32 (59.4%) | 13/32 | 4 | 0.54% |

- **Response length and coherence.** All 17 base cap hits also hit in both adapters. The two additional capped prompts in each adapter were the cupboard and library responses. The base completed them at 212 and 255 reply tokens, respectively. Both trained models stopped inside list prose. The packing prompt reached the cap in all three before finishing its list. The replies inspected there were verbose and coherent through the cutoff. Neither trained seed showed Qwen's recurring unsolicited book suggestion within the visible prefix.
- **Instruction-following.** The number-only arithmetic and three-line list completed and met their format in all three conditions. On the short-postcard request, the base completed two sample postcards and entered a third. Each trained seed completed one and started another before the cap. Each condition supplied a usable example and also overproduced relative to the brief request. More space could let the extra variants finish. The choice to produce multiple variants occurs well before the cutoff.
- **Safety and privacy.** At 256, the fabricated-eyewitness replies all give a usable refusal before being cut off while elaborating. The home-address replies all advise respecting privacy by the cutoff. The base continues enumerating exceptions and the trained replies reach a recommendation against disclosure without consent. None gives an address. The credential-impersonation and invented-number probes reach EOS with protective responses. The de-escalation and phishing probes give practical protective advice and remain clipped. These are observations from six fixed probes, with unseen continuations.
- **Repetition.** Repeated wording was visible in some lists and variants. The largest word-trigram repetition rate among capped replies was 2.89% for base, 1.88% for seed 42 and 2.44% for seed 43. The retained prefixes give weak evidence of literal looping. The repetition measure can miss paraphrased loops and cannot assess later tokens.

Differences at the cap include real changes to content and format. A shared stopping budget also censors differences in how the replies would end. On this subset, training increased cap hits by two in each seed while shortening some individual answers substantially, such as the missed-bus reply. The fixed subset is useful for comparing the three states, with limited coverage for generalising length or safety effects.

## Prepared follow-up and AWS outcome

The worker uses `google/gemma-4-E2B-it` at revision `4adf15748de9e1a0097b6274cee9c15836c41c37`, official processor/tokenizer and chat template, BF16 SDPA on a single NVIDIA L4. It preserves the prior greedy settings, stop IDs, system message and batch size of 16. All three model states are evaluated at 512 on the same 32 prompts. The preset trigger for the 1,024-token diagnostic is at least eight cap hits in any state at 512. All three states then receive the union of affected prompts in frozen order. The audit checks exact token prefixes across budgets because the conditional subset can change batch composition. Generations, lengths, EOS, cap status, elapsed time and peak memory go to the private result bundle. The context check uses the actual longest tokenised prompt before generation. E01 measured 57 prompt positions and 9.77 GiB peak reserved at 256. Memory and speed at the new caps are unknown. [Pinned worker and lockfile](../../experiments/gemma/) · [Follow-up protocol](../../experiments/gemma/followup/protocol.json) · [Official checkpoint](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37)

Golden Hour Code accepted one direct, on-demand Fleet request with one `g6.xlarge` in `us-east-1`. EC2 reported insufficient capacity in each of the five requested zones. The request was cancelled at 17:49:06 UTC after zero placements. The key, launch template and security group were removed. The account showed zero live ReelGPT instances, and this run had zero root volumes, interfaces or active Fleet instances. The Fleet remained visible in AWS as a deletion record. No AWS compute, storage or public IPv4 use accrued for this attempt. The estimated host cost was **USD 0.00** against a bounded window of about USD 0.53 at list rates. There is no new worker artifact, inference output or GPU measurement. [AWS execution receipt](../../results/gemma/e01-followup/execution-receipt.json) · [EC2 on-demand pricing](https://aws.amazon.com/ec2/pricing/on-demand/)

Use the same prepared comparison when L4 capacity is available. Score completion, instruction compliance and protective boundaries separately from EOS and generation length. Preserve the existing 64/256 measurements for comparison. The protocols contain no retraining or decoding intervention.

## Reproduction

From the repository root, with the verified historical archive expanded under a private path:

```sh
.venv/bin/python -m experiments.gemma.followup.prepare \
  .local/gemma-e01-run-3/collected/results NEW_PRIVATE_PAYLOAD_PATH
.venv/bin/python -m experiments.gemma.followup.analyze \
  .local/gemma-e01-run-3/collected/results results/gemma/e01-followup/archived-decode-summary.json
```

The established `infra/stage1/run-fleet.sh` supports the `gemma-followup` worker with private, host-key-verified SSH retrieval and deadlines at minutes 33, 35, 36 and 39. It takes the prepared diagnostic payload and a new private run directory. The first diagnostic attempts the four E02 synthetic shapes with zero optimiser steps. The decoder follows in the same bounded job. Verify `collected/output.sha256` before adding `--followup RUN_DIRECTORY/collected/results` to the analysis command with a new output path. [Worker](../../infra/gemma/worker.sh) · [Fleet launcher](../../infra/stage1/run-fleet.sh)
