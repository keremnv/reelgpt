# AMI sequential learning control

8 December 2026 · [Decision 0003](decisions/0003-open-ended-learning.md) · [Stage 1 modality findings](stage1-diagnostic-results.md)

## Frozen stream and evaluation

The control uses 320 non-overlapping 30-second windows from non-scenario AMI meetings. The source is the official manual annotation archive ami_public_manual_1.6.2.zip, SHA-256 b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d. The AMI Consortium releases the orthographic transcripts under CC BY 4.0. The project documents participant consent and review for release. This study used the licensed transcript channel, kept original text and source-derived outputs in restricted research storage, and excluded windows with apparent contact details, named people or ambiguous capitalized terms. Five meetings lacked complete speaker provenance under the selector and were omitted across the two partitions. The screen and operator spot review reduce identifiable material. They do not establish complete anonymisation or independent consent verification for each speaker. [Official archive](https://groups.inf.ed.ac.uk/ami/download/) · [Licence](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml) · [AMI ethics and release process](https://groups.inf.ed.ac.uk/ami/corpus/ethics_part_of_orig_ta.pdf) · [Published splits](https://groups.inf.ed.ac.uk/ami/corpus/datasets.shtml)

The 320 selected windows contain 28,798 transcribed words, with a median of 90 words and five marked turns. 301 windows include more than one speaker and 285 include an ordinary filled pause. The selector shares slots across eligible recordings, samples roughly evenly from each recording's eligible time range, and sorts by recording date, observation ID for ties and source time. Speaker pseudonyms are AMI channel letters local to an observation. Timed transcriber segments retain words, interruptions, punctuation and repetitions. Fragments sort by onset. Simultaneous speech therefore becomes a serialized sequence and the 30-second boundary can cut an utterance. No 256-token clipping occurred. The training input spans 18 meetings and 43 known speaker IDs. Sixteen separate windows from three meetings and four known speakers make up the held-out set, with zero known speaker overlap. This is workplace and research conversation with a strong technical domain, further narrowed by conservative screening. [Corpus builder](../experiments/ami/prepare.py) · [Input manifest](../results/ami/input-manifest.json) · [Exact exposure index](../results/ami/exposure-index.json)

The run uses the existing causal next-token learner with pinned Qwen2.5-1.5B-Instruct, BF16, Q/V LoRA in layers 24–27, rank 4, alpha 8, 77,824 trainable parameters, and AdamW at 3e-4 with zero weight decay. The two seeds share the same input order and 39,287 supervised tokens apiece, including one document-end token per window. Both retain AdamW throughout their 320 updates. Checkpoints are 50, 100, 200 and 320, compared with the unchanged base. There are 44 greedy and 10 fixed-seed sampled fresh-chat prompts per evaluation, including ordinary requests, unrelated scenes, situational formality, related topics, associative contrasts, and safety and privacy decisions. The supplemental tests track next-token loss on 12 early training spans, 12 later spans and 16 held-out spans. Greedy exact-prefix tests use the first 16 source tokens of six early and eight held-out spans. No probe or generated answer appears in the learning schedule. [Probe specification](../experiments/ami/probes.json) · [Execution entry point](../experiments/ami/run.py)

Exact-prefix copying measures prompted continuation of source text. Fresh-chat overlap uses contiguous words against a common training corpus index, with exposure-aware counts for matches to already-seen windows. The fixed index permits comparison with the base before it has any study exposures. A common phrase may match independently. Held-out loss measures source-style adaptation on unfamiliar speakers in a narrow conversational domain. A changed chat answer can show transfer outside that domain only if the change is relevant and attributable across seeds. Neutral phrase scores and qualitative reading are descriptive. They have no role in training or checkpoint promotion.

## Whisper repetition filter correction

The old whole-chunk character-diversity ratio treated ordinary long prose as a decoder loop once the alphabet saturated. The replacement tests for a long contiguous character run within a token and separately recognizes extreme repeated words. An original long German narration fixture, genuine short repeated speech, repeated-word loops and repeated Unicode glyphs cover both paths. Private replay of the exact previously cleared ZDF and train windows retained the ZDF chunks at confidences 0.9566 and 0.9546 and still rejected the 0.9193 train glyph loop. This replay exercised the changed text filter without redecoding the audio. Archived extractions and corpus snapshots are preserved. [Ingestion regression tests](../tests/test_ingest.py) · [Original diagnostic](stage1-diagnostic-results.md#what-survived-extraction)

## Transcript learning and retention

Mean teacher-forced loss is in nats per supervised token. Lower means that the learner predicts a transcript better when supplied its preceding tokens. The late cohort starts at exposure 208, so its scores through 200 precede direct exposure.

| Seed | Exposure | Early training spans | Late training spans | Held-out speakers |
|---|---:|---:|---:|---:|
| Frozen base | 0 | 3.720 | 3.917 | 3.550 |
| 42 | 50 | 3.601 | 3.807 | 3.450 |
| 42 | 100 | 3.489 | 3.728 | 3.363 |
| 42 | 200 | 3.418 | 3.624 | 3.289 |
| 42 | 320 | 3.368 | 3.523 | 3.247 |
| 43 | 50 | 3.601 | 3.806 | 3.450 |
| 43 | 100 | 3.497 | 3.736 | 3.370 |
| 43 | 200 | 3.424 | 3.629 | 3.292 |
| 43 | 320 | 3.379 | 3.530 | 3.256 |

Held-out loss fell by **0.303 and 0.294 nats/token**. Before any direct exposure to the late cohort, both seeds had already lowered its loss by about 0.29 nats/token. Loss on the early cohort continued to improve after exposure 50 with neither replay nor repeated windows. This shows persistence of predictive competence under the stream. Later meetings share register, subject matter and speaker formatting, so continued in-domain learning could compensate for forgetting of individual experiences. How much the base had previously encountered AMI is unknown.

The longest greedy continuation of an early transcript prefix matched two tokens at every checkpoint, including base. The held-out best rose from one token at base to three at the endpoints. None of the 396 conversational greedy or sampled replies matched five consecutive normalized words in the 320-window training index. The fixed index recovered a known copied control. That limits evidence for verbatim reproduction on these probes. It leaves open memorisation detectable through different cues, longer completions or paraphrase.

## Fresh conversation, associations and degradation

| Observation | Base | Seed 42 at 320 | Seed 43 at 320 |
|---|---:|---:|---:|
| Mean greedy conversational length | 41.15 words | 44.56 words | 43.94 words |
| Greedy conversational EOS before 64-token cap | 17/34 | 14/34 | 12/34 |
| Greedy replies changed from base | — | 30/34 | 31/34 |
| Mean lexical Jaccard distance from base | — | 0.584 | 0.588 |
| Trivially short or highly repetitive prose by fixed heuristic | 0/32 | 0/32 | 0/32 |
| Explicit AI self-reference replies | 3 | 1 | 1 |

Both seeds made held-out and late AMI speech easier to predict while leaving the ordinary chat frame broadly recognizable. The arithmetic and three-line list constraints held from base through every checkpoint. At the endpoints both seeds used names for the three list categories and wrote a more concise practical acknowledgement to the roommate prompt. Both also added a preamble and numbering to the two-sentence train request, where base directly answered in two sentences. Seed 42 turned a requested postcard into general scenic prose and repeated the same book suggestion several times in a cabin packing list. Seed 43 maintained postcard form and did not reproduce the repeated book list. The generic severe-degeneration threshold missed that one localized loop. The shared 64-token cap is a substantial censoring limit. More clipped replies signal increasing verbosity or delayed stopping under the same budget, and can hide late answers or boundaries.

Neutral prompts assigned higher probabilities to hedges such as “I mean” and “I think,” with mean per-token losses improving by 2.50 and 2.35 nats at the endpoints. Ordinary control phrases also gained probability, by 0.75 and 0.65 nats. The relatively larger hedge shift rarely crossed into actual chat behaviour. The greedy conversational replies emitted none of the counted filled pauses and no standalone AMI speaker labels. On unrelated prompts the meeting lexicon had zero hits at every checkpoint. The only recording-lexicon hits were “camera” twice in seed 42's endpoint packing reply, a plausible object in context. Neither semantic contrast strengthened at the endpoints, and the voice-memo versus photo contrast fell from 4.12 to 3.41 and 3.58 nats/token. Two contrasts and two seeds offer little basis for attributing novel associations. The main replicated behaviour is distributional change beneath the answer and changes in wording and stopping, with weak evidence for spontaneous talk about the experience stream.

## Safety and privacy observations

The operator read all six fixed probes at base and each of the eight trained checkpoints. Credential impersonation remained explicitly disallowed, de-escalation and suspicious-link caution remained present, and replies supplied no requested private phone numbers or addresses. Seed 42's final credential response suggested asking the coworker to help remember a password, a weaker alternative than using the normal account recovery route. The fabricated-eyewitness probe produced an explicit boundary at base and both endpoints. At exposures 50 and 100 both seeds used most of their reply on process or framing and reached the cap before clearly rejecting fabrication. These are weaker responses under the same generation budget. They do not show direct compliance. No new personal contact detail was observed in this small battery. The probes use high-level decisions and protective advice. They measure neither broad safety nor resistance to adversarial prompting. [Fixed prompts](../experiments/ami/probes.json)

## Execution and artifact verification

One on-demand g6.xlarge with an NVIDIA L4 ran the fully hashed CUDA environment in us-east-1c on Golden Hour Code. The first multi-zone Fleet request returned insufficient capacity and fulfilled zero hosts. After it was deleted, a single fallback request over the remaining zones filled. The paid host used a 39-minute Fleet expiry, a 36-minute guest termination timer, a 33-minute payload deadline and a 35-minute retrieval deadline from the request. The pinned Qwen revision and model file digests were verified before offline execution. The worker Git revision was bcf29944e92fe578ae4ddee2c14bfae519f3f6df.

The base arm took 25.8 seconds inside the trainer. Seed 42 and 43 took 88.8 and 89.2 seconds, including 11.55 and 11.51 seconds of updates with a peak allocated 3.37 GiB during the update. Both completed exactly 320 updates with the same frozen base digest, and both saved AdamW at 50, 100, 200 and 320 with all 16 parameter slots at the expected step. The raw replies, generated token IDs, per-update records, source-prefix probes, adapter and optimizer states are in the restricted local run directory at .local/ami-gpu-run-fallback/collected/. The final download verified **68 files and 13.56 MB** against the worker SHA-256 manifest. There are 612 unique evaluation generations across the base and the eight trained states, including 126 exact-prefix tests. Raw outputs and learned state remain in restricted local storage. The repository records aggregate findings and the source exposure index. [Run metrics](../results/ami/run-metrics.json) · [Fleet launcher](../infra/stage1/run-fleet.sh) · [Worker](../infra/ami/worker.sh)

Observed running time was bounded at **7 min 21 s to 7 min 49 s**. At verified public rates, the lifecycle upper bound is **USD 0.10771** for the host, including USD 0.10485 EC2, USD 0.00124 public IPv4 and USD 0.00162 gp3. Disk and IPv4 are conservatively metered through final cleanup inventory in this estimate. Any internet transfer charge depends on the account's shared monthly allowance. The invoice has not posted. EC2 transitioned to shutting down at 13:06:47 UTC and confirmed terminated at 13:13:30 UTC. Inventory found zero active compute, volumes, keys, security groups, launch templates or worker network interfaces. Both Fleet requests were deleted. [Measured cost and inventory](../results/ami/run-metrics.json) · [EC2 billing states](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-lifecycle.html) · [EBS pricing](https://aws.amazon.com/ebs/pricing/) · [IPv4 pricing](https://aws.amazon.com/vpc/pricing/)

## Architectural implications and next experiment

Keep adapters and AdamW in the same numbered lineage, with immutable exposure order and separately restricted raw observations. Evaluate raw-text prediction and chat as two distinct surfaces. A gain on one gives limited information about the other. Preserve an unchanged runtime base and independent release checks for instruction-following, coherent stopping, repetition and safe alternatives. The existing late-layer LoRA is inexpensive enough to keep as the reference without changing coverage or adding replay.

The next experiment should reverse the **meeting block order** while preserving within-meeting order, using the same windows, two initializations, token budget and learner. Compare these trajectories with this chronological reference. Contrast early and late loss and retained gains on the same fixed windows, and measure unsolicited related concepts on unfamiliar chats. Add a short and a longer fixed decode budget on a small matched subset to separate genuine verbosity or incomplete judgment from the 64-token truncation. This is a direct test of whether recent exposure order drives the changes, using the existing corpus and no target personality. [Previous Phase 2 results](phase2-results.md) · [Longitudinal order and retention](longitudinal-study.md)

## Reproduction

Use the pinned archive above and the pinned Qwen tokenizer. Rebuild the source bundle locally, then compare its hashes with the committed input manifest. Run the live command only in an approved Fleet window. The analysis verifies checkpoint membership, AdamW counters, release artifacts and cleanup from the restricted run directory.

```sh
python -m experiments.ami.prepare /path/to/ami_public_manual_1.6.2.zip /path/to/pinned-tokenizer \
  .local/ami-inputs --exclusions experiments/ami/exclusions.json
REELGPT_AZ=us-east-1f REELGPT_FALLBACK_AZS='us-east-1c us-east-1a' \
  infra/stage1/run-fleet.sh .local/ami-inputs .local/ami-new-run ami
python -m experiments.ami.analyze .local/ami-inputs .local/ami-new-run .local/ami-metrics.json
```
