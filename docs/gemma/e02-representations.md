# E02 · Four-arm PeerTube representation comparison

9 December 2026 · Prepared for review · [Decision 0003](../decisions/0003-open-ended-learning.md) · [E01 chronological baseline](e01-chronological-ami.md)

The matrix fixes the exact 63 successful PeerTube records in archive order. Two corrupt downloads sit outside that historical snapshot. All 63 have text and none carry an accidental-duplicate flag. Each arm uses the same selected caption, speech and OCR observations once per experience. The prior Qwen study used three arms, one seed and 100 shuffled exposures from these 63 records. Its loss and drift results are historical context. [Corpus manifest](../../corpora/phase2/peertube-ingested/manifest.json) · [Historical results](../phase2-results.md#8-peertube-representations-63-real-clips-100-exposures)

## Common source and formatting

A checksum verifies the corpus. The compiler replays the historical observation selection on the stored speech merge and OCR groups. It checks the exact bytes of all three archived representations and then verifies that arms A and B match the corresponding archived views. This fixes the deduplication decisions before rendering any arm. The new E03 corrections apply to future ingestion and cannot change this matrix.

| Arm | Formatting |
| --- | --- |
| A · Concatenation | Caption, combined speech and OCR, in that order, separated by blank lines. Speech segments join with spaces and OCR entries with newlines. |
| B · Channel labels | A's exact channel blocks with `[Caption]`, `[Speech]` or `[On-screen text]` on a preceding line. |
| C · Temporal ordering | Untimed caption first under its label. Order retained speech and OCR together by supported start or first sampled appearance. Each observation gets its source label. |
| D · Temporal ordering with timestamps | C's exact observation order, labels and text. A timed line adds `@1.234s` after its label, using seconds from the recorded video start and the stored decimal precision. |

All arms omit empty channels. Within timed ties, speech precedes OCR and each channel keeps archive order. An untimed or invalid speech/OCR observation comes after the timed lines, in stable channel and source order, with its label. D prints a time only when the record contains a finite nonnegative numeric time within the recorded duration where known. It never substitutes zero for a missing time. Genuine zero is permitted. OCR time denotes the first sample in a retained group, so it does not establish exactly when an overlay appeared. ASR times can mark the start of a coarse window. The frozen set has no unplaced speech or OCR entries under these checks. C and D isolate the explicit timestamps. B to C also changes grouping and label frequency as part of the temporal representation. [Formatter and matrix builder](../../experiments/gemma/e02/build_matrix.py)

## Matrix, comparisons and review gates

| Arm | Exposures per seed | Supervised tokens per seed | Longest complete input | Inputs above the 258-token G1 fixture envelope |
| --- | ---: | ---: | ---: | ---: |
| A | 63 | 13,522 | 1,410 | 16 |
| B | 63 | 14,144 | 1,425 | 16 |
| C | 63 | 20,318 | 3,172 | 18 |
| D | 63 | 25,884 | 4,969 | 24 |

The eight runs cross these arms with seeds 42 and 43. All use the pinned Gemma checkpoint and G1's BF16 eager training, raw BOS/EOS objective, LoRA targets, rank and scale, and persistent AdamW. Each sequence retains its complete content. Exposure-matched checkpoints are 0, 10, 25, 50 and 63. For token matching, use A's cumulative supervised counts at those checkpoints within common support, then save the nearest existing cumulative prefix in each arm. Ties use the earlier exposure. At A's final token count, the nearest B, C and D checkpoints are 58, 45 and 34. Comparing these checkpoints balances token budgets approximately and leaves different amounts of source content seen. The matrix preserves both axes and actual differences.

Use the frozen AMI conversational battery to compare ordinary behaviour, topic and register changes, repetition, coherence, EOS, safety and privacy. Report per-arm loss on its own targets separately from common held-out loss. Use the original 16 held-out AMI transcript windows in a common raw representation for the latter. That is a cross-domain control. For source-specific retention, the manifest pins the first retained observation with at least eight Gemma tokens per available channel. Check next-token loss after its fixed prefix before and after exposure at the regular checkpoints. Use the same retained text for all four arms. This is a retention probe on the training sources. No in-domain held-out PeerTube result is claimed.

The earlier provenance record preserves uploader licence labels, accounts and download permission. A live metadata pass verified matching UUIDs and licence claims, with downloads enabled, for 62 of 63 records. The origin metadata for pt-037 could not be verified on this pass. The later item-level audit found specific rights holds for 23 of these records and cleared one for a limited diagnostic scope. The other 39 have historical source claims without a documented item-level training clearance in this repository. Exact rights need resolving for any future training launch. Keep all 63 rows in the design so any proposed exclusions or observation changes can be reviewed together. [Origin claims](../../results/gemma/e02/origin-claims.json) · [Permission evidence](../stage1-execution-gate.md) · [PeerTube publishing metadata](https://docs.joinpeertube.org/use/create-upload-video) · [Creative Commons AI guidance](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/)

The longest D sequence is below Gemma's context limit and well outside the validated short-window envelope. Its BF16 logits plus a full FP32 loss cast alone would account for roughly 7.28 GiB, before loss temporaries, activations, gradients and the foundation. Test this exact length under the agreed training implementation if rights and the experiment are approved. If it fails, bring the capacity or representation choice back for review before changing the one-exposure policy. E01 review, E02 protocol review, rights resolution and an L4 memory gate remain prerequisites. The builder produces manifests only. [Immutable eight-run matrix](../../results/gemma/e02/matrix.json)

```sh
experiments/gemma/.venv/bin/python -m experiments.gemma.e02.build_matrix \
  PINNED_GEMMA_METADATA_DIR .local/gemma-e02-matrix-check.json
cmp .local/gemma-e02-matrix-check.json results/gemma/e02/matrix.json
```
