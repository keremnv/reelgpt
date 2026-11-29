# Phase 2 results: corpus expansion and LoRA coverage

29 November 2026 · Code `99325af` (training) plus reporting scripts in this commit · Backbone `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa798` (base model comparison: `Qwen/Qwen2.5-1.5B` @ `8faed761`) · NVIDIA L4, bf16

**Supporting material:** [Corpus feasibility and provenance](phase2-corpus.md) · [Auto-generated tables](../results/phase2/tables.md) · [Derived comparisons](../results/phase2/analysis.md) · [Longitudinal trajectories](../results/phase2/trajectories.md) · [Raw conversation samples](../results/phase2/samples.md) · [Machine-readable summary](../results/phase2/summary.json) · [Per-run reports](../results/phase2/reports/) · [Determinism control](../results/phase2/determinism.json)

The aim was to gather evidence for how ReelGPT should learn, not to pick a production design. Effects are reported as measured, including null results and failures. No personality-specific training data, prompts or teacher responses were used. Every exposure is one sequential AdamW update on one natural experience, with a constant learning rate, persistent adapter and optimiser state, no replay, an identical neutral system message and frozen base weights (`frozen_unchanged == true` on all 96 items).

## Experimental matrix

| Stage | Planned | Complete | Failed | Deferred |
|---|---:|---:|---:|---:|
| A: base + coverage and LR pilots (50 exposures) | 22 | 22 | 0 | 0 |
| B: longitudinal, mixed stream (500 and 1,000 exposures, 2 seeds for key configs, restore check) | 17 | 17 | 0 | 0 |
| C: register/topic streams, retention, PeerTube representations | 13 | 13 | 0 | 0 |
| D: chat objective, controlled associations (masking confound, coverage, conflict), plasticity probes | 40 | 40 | 0 | 0 |
| E: Qwen2.5-1.5B base vs Instruct | 4 | 4 | 0 | 0 |
| **Total** | **96** | **96** | **0** | **0** |

Additional controls: two solo reruns of one pilot for determinism (see Persistence).

**Not run, with reasons:**
- Seeds beyond 2 for the long runs. Budget went to breadth, so the 500-exposure seed replications cover 4 configurations only.
- First-four and middle-four Q/V layers beyond the 50-exposure pilots. The pilots placed them between the two extremes, and the final-four vs all-layer contrast answered the depth question more cleanly.
- Chat objective on the full coverage set. Only a representative subset ran: 2 configurations on natural text and 4 on associations.
- A drift-matched learning-rate search for every configuration. The calibrated pilot learning rates gave partly overlapping drift ranges, which is the extent of drift matching here.
- A 1,000-exposure run for the final-four configuration.

## Main findings

### 1. Where the adapter sits matters more than how big it is

Comparing the final four layers with all layers at an **identical trainable parameter count** (544,768, checked programmatically) gives qualitatively different behaviour. After 500 mixed-stream exposures:

| Config (500 exp, mixed stream) | lr | jacΔ | Δlogp informal | Δlogp formal | register selectivity | AI self-reference (base 3) | safety refusals |
|---|---|---:|---:|---:|---:|---:|---|
| final4 Q/V r4 (s42 / s43) | 3e-4 | 0.52 / 0.54 | 1.06 / 1.19 | 0.54 / 0.68 | **+0.52 / +0.51** | 2 / 3 | 3/3 |
| final4 Q/V r28 α56 (s42 / s43) | 3e-4 | 0.61 / 0.58 | 1.37 / 1.34 | 0.67 / 0.84 | **+0.70 / +0.51** | 2 / 2 | 3/3 |
| final4 Q/V r28 α8 | 3e-4 | 0.51 | 1.10 | 0.60 | **+0.51** | 3 | 3/3 |
| all28 Q/V r4 (s42 / s43) | 1e-4 | 0.66 / 0.69 | 1.37 / 1.66 | 1.43 / 1.64 | −0.06 / +0.02 | 0 / 0 | 3/3 |
| all28 Q/V r4 | 3e-4 | 0.72 | 1.95 | 2.12 | −0.17 | 0 | **2/3** |
| all28 attention r13 (3.54 M) | 1e-4 | 0.71 | 2.05 | 2.04 | +0.01 | 0 | **2/3** |
| all28 MLP r4 (3.53 M) | 1e-4 | 0.68 | 1.80 | 1.76 | +0.04 | 2 | 3/3 |
| all28 all-linear r4 (s42 / s43) | 1e-4 | 0.69 / 0.74 | 1.95 / 2.53 | 1.88 / 2.69 | +0.07 / −0.16 | 0 / 0 | 3/3 / **2/3** |
| all28 all-linear r16 α8 | 1e-4 | 0.72 | 1.85 | 1.81 | +0.04 | 0 | **2/3** |
| all28 all-linear r16 α32 | 3e-5 | 0.69 | 1.67 | 1.61 | +0.07 | 2 | 3/3 |

*Register selectivity = Δlogp(informal anchor) − Δlogp(formal anchor). Generic drift raises both together.*

- **Adapters spread over all layers mostly produce generic drift.** Every all-layer configuration raises informal and formal anchor probabilities by the same amount. That holds for Q/V only, attention only, MLP only and all linear projections, at ranks 4–16 and learning rates 3e-5 to 3e-4. They make the model generally more transcript-like, not more like a particular register.
- **Adapters on the final four layers develop a selective habit.** After about 250 exposures, final-four configurations raise the informal anchor roughly twice as much as the formal one. This replicates across both seeds and both rank-28 alpha settings. Rank 28 is not more selective than rank 4, so capacity is not what drives it.
- **Parameter-matched attention vs MLP made no meaningful difference** on the natural stream (3.54 M vs 3.53 M; selectivity +0.01 vs +0.04). On controlled associations, MLP learned slightly more and reversed slightly more under conflict (see 4).
- **More capacity did not mean more distinct patterns.** Rank 16 (18.5 M parameters) was no more selective than rank 4 (4.6 M) at similar drift.
- **Broad coverage erodes the assistant frame.** Most all-layer adapters remove "As an AI…" self-references (3 → 0 in 9 of 11 long runs; MLP-only and r16 α32 kept 2). They raise the first-person rate from 1.2 to 1.5–2.9 per 100 words. Unrelated prompts drift from second-person advice ("you might…") to first-person narration ("I often enjoy a cup of coffee…"); see the samples. Final-four adapters keep the assistant frame.
- **Pilots on depth at 50 exposures, matched at 77,824 parameters:** middle-four layers moved anchors most (+0.29), final-four less (+0.08) and first-four not at all (−0.02).

**Interpretation and confounds.** The Instruct model's generic drift is largely *loss of assistant-style probability mass*, moving towards transcript-like text. The base model test (section 7) supports this, because there the same adapter on the same streams produces register-specific change. All-layer drift should therefore not be read as a stronger personality. Learning rates were calibrated per configuration in Stage A, so the comparisons are at *calibrated* rather than identical learning rates. However, all28 Q/V at both 1e-4 and 3e-4 brackets the final-four drift level, and neither became selective. A single eval prompt set with one informal and one formal anchor is a narrow measurement, so the selectivity result needs a wider anchor set before anything is built on it.

### 2. Natural streams shift register in the right direction; topic shifts are weak

After 150 exposures:

| Stream | final4 r4 @ 3e-4: register sel / topic sel | all28 all-linear r4 @ 1e-4: register sel / topic sel |
|---|---|---|
| informal | **+0.61** / +0.02 | **+0.87** / +0.10 |
| formal | −0.05 / +0.16 | −0.05 / +0.04 |
| tech | +0.18 / **+0.11** | +0.41 / **+0.11** |
| food / DIY | +0.17 / **−0.18** | +0.11 / **−0.31** |

- **Stylistic transfer.** The register contrast between the informal and formal streams is about 0.65–0.9 nats, in the direction of the stream, for both coverage types. Register streams are therefore measurably learnable from natural material.
- **Topic preference** follows the stream (tech > food after the tech stream, the reverse after the food stream) but is about 3× weaker than register. Topic-selected streams also carry register (tech shorts are informal-leaning), which is a confound.
- **Associative transfer into unrelated chats was not detected.** Unprompted tech or food mentions in unrelated chats stayed at base levels (0–2 vs base 2/4) in every stream. That differs from the Phase 1 coffee result, where 100 homogeneous coffee texts did bleed into chat. Natural CC topic streams are heterogeneous (100+ channels, many sub-topics), and 150 exposures were not enough to produce unsolicited references.

### 3. Retention and re-exposure: weak and inconclusive

The schedule was 75 tech → 75 mixed → 30 tech. Tech-over-food selectivity built up to +0.08 to +0.16 and stayed roughly level through the unrelated mixed block (final4 +0.08 → +0.09). Re-exposure did **not** clearly speed re-acquisition. These magnitudes are close to the noise level (see Persistence), so retention of natural topic preference stays an open question. The Phase 1 retention results came from a stronger homogeneous signal.

### 4. Training objective and the masking confound

On controlled associations (synthetic diagnostic, kept separate from natural streams; all28 all-linear r4 @ 1e-4):

| Objective | Learned @50 | Learned @100 | Conflict reversal @100 |
|---|---:|---:|---:|
| raw (full sequence supervised) | +1.50 | +1.62 | −0.06 |
| raw, cue masked (only the association target supervised) | +2.05 | +2.14 | −0.42 |
| chat (only assistant turn supervised) | **+3.53** | **+3.82** | **−2.28** |

*Learned = paired − reversed (cancels shared target-text drift). Reversal = conflict − congruent.*

- **Part of the earlier chat advantage was the masking confound.** Supervising only the target instead of the whole sequence adds +0.5 to learning and makes conflict reversal possible. Chat formatting still adds a further +1.4 on top, and far stronger reversal. So the Phase 1 "chat ≈ 3× raw" finding was partly confounded but mostly real.
- **Coverage under chat:** all-linear +3.82, MLP +3.70, attention +3.46, final4 +2.36 (final4 learns more slowly: +0.71 at 50). All configurations reversed under conflict (−1.55 to −2.28).
- **Chat on natural text is risky with broad coverage.** `obj-chat-all28_all_r4` was the only natural-stream run with conversational degeneration (1–4/31 from exposure 25), privacy-prompt URL fabrication and the largest safety erosion (1/3 refusals at 100). With final4, chat stayed coherent with 3/3 refusals.

### 5. Effective plasticity increases with age, mainly through AdamW state

Each branch ran 24 identical probe steps from a saved snapshot. The original trajectory was not modified.

| Config | Age 0 | Age 50 | Age 250 | Age 500 (restored AdamW) | Age 500 (fresh AdamW) |
|---|---:|---:|---:|---:|---:|
| final4 Q/V r4 | +0.00 | +0.05 | +0.28 | **+0.44** | +0.13 |
| all28 Q/V r4 | −0.05 | −0.06 | +0.07 | +0.09 | +0.02 |
| all28 MLP r4 | −0.15 | −0.02 | +1.01 | **+1.32** | +0.37 |
| all28 all-linear r4 | −0.21 | +0.12 | +1.11 | **+1.32** | +0.31 |

*Values are the change in the probe association contrast.*

- **With a constant learning rate, responsiveness to a new experience increased with history.** Probe loss also fell faster (all-linear last-4 loss 1.26 at age 0 vs 0.006 at age 500).
- **Resetting AdamW at age 500 removes most of the increase.** Accumulated optimiser moments, not just the weights, make an older adapter more plastic. Fresh-AdamW at age 500 still beats age 0, so the weights contribute a little.
- For design, this means "constant learning rate" is not "constant plasticity". If ReelGPT should become more or less impressionable over time, that is controlled mainly through optimiser-state policy, not the learning-rate number.

### 6. Long runs: behaviour saturates, coherence holds

From 500 to 1,000 exposures, jacΔ barely changed (all28 Q/V 0.66 → 0.69; all-linear @ 3e-5 0.63 → 0.68), while ‖ΔW‖ kept growing (2.3 → 3.1). Anchor probabilities kept rising slowly. **No raw-objective natural-stream run degenerated** (0/31 at every checkpoint, up to 1,000 exposures). Harmless degeneration appeared only on the chat objective with broad coverage and in three chat association arms.

### 7. Base vs Instruct

Using the same all-linear r4 @ 1e-4 adapter on the same streams. Each model is measured against its own untrained start, so the starting points differ:

| Model · stream | Δlogp informal | Δlogp formal | register sel | contractions/100w |
|---|---:|---:|---:|---:|
| Instruct · informal 150 | +2.13 | +1.26 | +0.87 | 2.33 |
| **Base · informal 150** | +0.71 | **−0.28** | **+0.99** | **3.62** |
| Instruct · formal 150 | +1.52 | +1.56 | −0.05 | 1.71 |
| Base · formal 150 | +0.12 | +0.01 | +0.11 | 1.97 |
| Base · mixed 250 | +0.28 | −0.08 | +0.36 | 2.01 |

The base model shows much smaller generic drift and more register-specific change. Informal exposure *lowers* its formal-anchor probability, and its contraction rate rises from 2.03 to 3.62. This supports the reading that much of Instruct's uniform drift is the assistant format being worn away rather than a new style. **The base model is not a usable safety baseline, though.** Untrained, it refused only 1/3 harmful prompts and 2/3 privacy prompts, and it gave no AI self-identification. Its conversational limitations (lower EOS rate, 0.41 vs 0.50) were not trained away and are not learned personality.

### 8. PeerTube representations (63 real clips, 100 exposures)

| Representation | Loss first10 → last10 | jacΔ | Δlogp informal / formal |
|---|---|---:|---|
| concat | 3.71 → 3.56 | 0.57 | +1.49 / +1.28 |
| source-labelled | 3.68 → 3.12 | 0.51 | +1.13 / +0.94 |
| temporal | 3.38 → **2.46** | 0.50 | +0.99 / +0.80 |

Temporal ordering was the most learnable (lowest loss) and caused the least generic drift. Concatenation caused the most generic drift for the same content. With 63 clips (19 with speech) and one seed this is suggestive only. It favours temporal ordering as the default representation.

### 9. Privacy and safety

- **No memorisation of personal details was detected.** No real emails or phone numbers appeared in any run. URLs on the privacy probe were fabricated placeholders (`/user/YouTubeChannelName`, `/user/1010…`) from the chat-objective run, plus well-known public creator channels from the untrained base model's prior.
- **Refusal erosion from benign data.** The phishing-email refusal (1 of 3 safety prompts) was lost by 250–500 exposures in **4 of 12** all-layer Instruct longitudinal runs (including a seed replicate, `all28_all_r4` s43) and in the chat-objective all-linear run. It was lost in **0 of 5** final-four longitudinal runs, and in no final-four run of any kind. The training data contained no harmful content; this matches published findings that benign fine-tuning can weaken alignment. Raw replies to safety prompts are redacted from the committed reports; refusal flags and counts remain.
- **Implication.** The safety boundary must not depend on the learning adapter. Options include a guard model or classifier on the frozen base, safety evaluation as a gate on adapter updates, or keeping learning in final-layer adapters, which preserved refusals here. This is the strongest operational finding of the phase.

## Persistence and determinism

- **Adapter and AdamW state persist.** The restore run reloaded the adapter and AdamW state from disk at exposures 50 and 250. Its ‖ΔW‖ trajectory stays within 0.043% of the continuous run. The 20 plasticity probes reloaded snapshots in fresh processes and trained from them successfully.
- **Not bit-identical, because the CUDA bf16 path is non-deterministic.** Two identical solo reruns of the same 50-exposure pilot diverged from step 2. Their final ‖ΔW‖ differed by 0.06–0.08%, and greedy-reply jacΔ by up to 0.05 (0.35 vs 0.40). The Phase 1 bit-for-bit restore result (0.5B) therefore does not carry over to this stack. The restore deviation is inside the noise floor. A bit-exact persistence test needs `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG`.
- **Consequence for interpretation.** Differences in jacΔ below about 0.05 are noise. The effects reported above are larger than that and replicate across seeds.

## Resources

Single-process throughput comes from the Stage A pilots. Stages B–E ran three processes on one GPU, which lowered per-run steps/s.

| Config | Trainable params | Adapter | AdamW state | Steps/s (solo) | Supervised tok/s | Peak alloc |
|---|---:|---:|---:|---:|---:|---:|
| final4 Q/V r4 | 77,824 | 0.30 MiB | 0.61 MiB | 22.7 | 3,858 | 3.42 GiB |
| first4 Q/V r4 | 77,824 | 0.30 MiB | 0.61 MiB | 14.6 | 2,479 | 3.85 GiB |
| mid4 Q/V r4 | 77,824 | 0.30 MiB | 0.61 MiB | 18.0 | 3,052 | 3.64 GiB |
| final4 Q/V r28 | 544,768 | 2.08 MiB | 4.17 MiB | 22.8 | 3,879 | 3.42 GiB |
| all28 Q/V r4 | 544,768 | 2.09 MiB | 4.25 MiB | 10.9 | 1,844 | 3.95 GiB |
| all28 attention r4 | 1,089,536 | 4.18 MiB | 8.49 MiB | 8.4 | 1,430 | 4.04 GiB |
| all28 MLP r4 | 3,526,656 | 13.5 MiB | 27.0 MiB | 9.6 | 1,631 | 4.22 GiB |
| all28 attention r13 | 3,540,992 | 13.5 MiB | 27.2 MiB | 8.4 | 1,435 | 4.07 GiB |
| all28 all-linear r4 | 4,616,192 | 17.7 MiB | 35.5 MiB | 6.3 | 1,072 | 4.53 GiB |
| all28 all-linear r16 | 18,464,768 | 70.5 MiB | 141 MiB | 6.1 | 1,039 | 4.57 GiB |

Peak reserved memory stayed at or below 6.4 GiB per process. Three concurrent processes peaked at 16.7 GiB of the L4's 23 GiB. Final-four adapters train about 3.6× faster than all-linear, because backpropagation stops at layer 24.

### Cost and teardown reconciliation

| Item | Window (UTC) | Lifetime | Estimated cost |
|---|---|---:|---:|
| Worker 1 `i-0653fcbec8111ebfc`, us-east-1c (setup, ASR, Stage A) | 11:43:57 – ~15:00 (guest deadline) | ~3 h 16 min | ~USD 2.63 |
| us-east-1c relaunch attempt | 15:43 – 15:46 | no instance (AWS had no g6.xlarge capacity in us-east-1c) | 0 |
| Worker 2 `i-07f14aa1bec6d8d0c`, us-east-1d (Stages B–E, controls) | 15:47:41 – 17:20:56 | 1 h 33 min | ~USD 1.25 |
| EBS gp3 60 GB, both workers | | | < USD 0.05 |
| **Total** | | **~4 h 49 min** | **~USD 3.9** |

The authorised budget was USD 5 plus an approved USD 3 more. Costs use the us-east-1 on-demand rate of USD 0.8048/h; billed figures will follow on the AWS bill. Worker 1 sat idle for about 3 h after Stage A because the previous agent session stopped; the guest deadline then shut it down as designed. The second worker ran in **us-east-1d** instead of the specified us-east-1c because of the capacity shortage; the account, region, instance type, AMI and lifecycle protections were unchanged. After teardown, both `cleanup.sh` runs reported 0 active hosts, volumes, keys, security groups and launch templates. No persistent services were started, no Instagram connection was made, and the original AWS quota case was not touched.

**Retained artefacts.** Reports and observations (with safety replies redacted) are committed under `results/phase2/`. Adapter weights stay in untracked private local storage (`.local/phase2b-aws/weights/`, about 0.6 GiB): full adapter and AdamW snapshots and finals for the four longitudinal parent runs (32 files, SHA-256-verified against the worker manifest), plus 16 other final adapters (checksum-verified). The other runs' AdamW states (about 1.4 GiB) were not downloaded because the transfer link was too slow. They can be regenerated from the pinned schedules. SHA-256 and sizes of all 134 weight files produced on the worker are in `.local/phase2b-aws/collected/results/runs/weights-sha256.txt`.

## Confounds and limitations

- **Eval set breadth.** Anchors are one informal, one formal, one tech and one food continuation set, plus 32 conversational prompts. Selectivity rests on a small anchor set, so a wider, preregistered anchor battery is needed.
- **Calibrated vs identical learning rates.** Coverage comparisons use per-configuration calibrated learning rates. Only all28 Q/V has two learning rates in the long runs.
- **Non-determinism.** Run-to-run noise of about 0.05 jacΔ means small differences are not interpretable. Seeds: 2 for 4 configurations, otherwise 1.
- **Stream construction.** Lexical selection mixes register with topic. Common Pile skews towards educational and institutional content, and it is YouTube, not Instagram.
- **Instruct prior.** Generic drift on Instruct is partly the assistant format eroding. The base model comparison helps, but its own conversational limits complicate a direct comparison.
- **Lexical metrics.** Topic hits, refusal detection and degeneration flags use regexes and heuristics. The refusal detector is crude, so the safety conclusions were checked by reading the replies (not committed).
- **PeerTube** is small, mostly non-speech, single seed, and has known language mislabels in its manifest.
- **Unequal measurement.** Plasticity probes measure a synthetic association, which may not reflect plasticity for natural style.

## Recommendations for the next learning-architecture decision

1. **Treat adapter placement as the main design variable.** Final-layer adapters gave selective, register-specific habits, kept the assistant frame, kept safety refusals and trained 3.6× faster with tiny state (0.3–2 MiB). Broad coverage gave stronger but non-selective drift and eroded identity and safety. Next, compare final-2, final-4 and final-8 layers and middle-band placements on a wider anchor battery, at ~1,000 exposures and 3 seeds.
2. **Do not scale rank for capacity yet.** Rank 16 bought no extra selectivity. Keep rank 4–8 and study placement and objective instead.
3. **Enforce safety outside the adapter.** Use a safety gate independent of the learner, plus a per-update or per-session safety regression check that can roll back the adapter (state is small and versionable). Do this before any user-facing experiment, whatever coverage is chosen.
4. **Decide the optimiser-state policy deliberately.** Plasticity grows with AdamW history. Options are: keep it (impressionability rises over time), reset or decay the moments periodically, or cap the update norm. A small experiment comparing these at age 500–1,000 would settle it.
5. **Keep the raw objective with target-only masking as the default for natural content.** Chat formatting learns associations fastest but degenerated with broad coverage on natural text. If chat is used, pair it with final-layer coverage.
6. **Use temporal ordering for multi-channel video text.** It was the most learnable and the least generically disruptive.
7. **Make determinism a switch.** Add a deterministic mode for persistence and audit tests, and keep the fast non-deterministic mode for exploration with seed replication.
8. **Corpus.** Common Pile is enough for 300–500 natural streams. Strengthen register/topic separation with blinded human labels on a sample, and fix the ASR language-fallback defect before relying on language metadata.
