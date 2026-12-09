# Experience store and training scheduler

9 December 2026 · Proposed architecture · [Decision 0003](decisions/0003-open-ended-learning.md)

A submitted Reel can be stored as soon as ReelGPT accepts it. A model update happens later, once extraction and eligibility checks have produced a training sequence and a scheduler has bundled it in order. Keeping those records separate lets us answer what the user sent, what the system observed, and what the learner actually consumed. The learner remains an open-ended, text-first experiment. Evaluation describes emerging behaviour and checks integrity and safety before promotion. [Decision 0003](decisions/0003-open-ended-learning.md)

## Concepts and lifecycle

| Concept | Meaning |
| --- | --- |
| Submission | A logical user event with its own identity and receipt order. Delivery retries can refer to the same event. |
| Experience | The content available for learning from a submission, linked to the media and other source inputs. The default is one experience per accepted submission. |
| Observation | Information from an extraction channel, such as a creator caption, subtitle cue, ASR segment or OCR detection, with timestamps, confidence where available, and extraction provenance. |
| Representation | A versioned, faithful training view assembled from selected observations. The experience can have several views, and a bundle selects one explicitly. |
| Exposure | An actual training example consumed by the learner. A queue entry plans an exposure. Its consumption is recorded when the corresponding training state is durably committed. |
| Training bundle | An immutable, ordered collection of the exposure entries selected for a run. It fixes membership, order and exact input versions before training starts. |
| Training job | Execution of one bundle from a specified parent model and optimiser state. An interrupted job can have several attempts under the same identity. |

```mermaid
flowchart TD
    A[User submits a Reel] --> S[Persist submission and receipt order]
    S --> E[Create experience linked to source assets]
    E --> O[Record channel observations and extraction outcomes]
    O --> R[Assemble versioned training representations]
    R --> Q{Eligible usable representation?}
    Q -->|Yes| P[Plan exposure in the learner's pending queue]
    Q -->|Textless, failed or held| H[Record outcomes and track eligible retries]
    P --> B[Scheduler seals one ordered bundle for the learner]
    B --> J[Job consumes entries and commits checkpoints]
    J --> C[Register candidate model version]
    C --> G{Promotion checks pass?}
    G -->|Yes| V[Atomically select active model version]
    G -->|No| K[Record and hold candidate]
```

## Current implementation

| Area | Existing behaviour and the gap to close |
| --- | --- |
| Ingestion | A local batch pipeline takes a manifest with caller-supplied experience IDs. It stages caption, subtitles, audio and OCR, then writes extraction and assembled fields into JSONL records. Staging retains the supplied raw caption, while the final extraction record keeps the cleaned caption. The corpus writer records checksums. There is no durable user submission or media catalogue. [Ingestion and manifests](../reelgpt/ingest.py#L785) |
| Representation | Ingestion emits `concat`, `labelled` and `temporal`. The `training_text` field resolves to `concat`. The Phase 2 comparison selects variants explicitly. The current temporal formatter assigns missing timestamps to zero. A production temporal view needs an explicit way to represent untimed observations. [Formatter](../reelgpt/ingest.py#L408) · [Phase 2 schedule builder](../experiments/phase2/build_matrix.py#L20) |
| Identity and failure | The corpus builder flags matching media or normalised text within a run. It has no delivery event key. Finalised records can be textless even when a channel failed or was disabled. The staged CLI logs certain media failures separately, while other paths can abort on an exception. There is no persistent per-experience retry or eligibility state. [Extraction outcomes and duplicate flags](../reelgpt/ingest.py#L839) · [CLI](../reelgpt/ingest.py#L1039) |
| Training and recovery | The Phase 2 trainer consumes a prepared schedule, skips textless entries, caps target tokens, counts supervision and can save adapter and AdamW state. The Stage 1 fixture verified fresh-process restoration of adapter and optimiser state. The AMI runs exercised ordered schedules and verified checkpoint receipts. A durable queue, job cursor and commit ledger are still missing. [Phase 2 trainer](../experiments/phase2/train_eval.py) · [Recovery result](stage1-diagnostic-results.md#fresh-process-sequential-lora-recovery) · [AMI results](ami-learning-results.md) |
| Serving | The local chat CLI can load an adapter path. The experiment runner records run inputs and outputs. An authoritative active model pointer, candidate checks and serving rollback have yet to be implemented. [Chat CLI](../reelgpt/chat.py) · [Run conventions](experiments.md) |

AMI meeting reversal changed replies for both seeds with exactly the same final set of exposures and supervised token budget. That makes exposure order part of the experiment record. The result covers one corpus and two seeds, and leaves product cadence and accumulation thresholds open. [Meeting order reversal](ami-order-reversal.md#implications-and-next-experiment)

## Experience store

The store owns receipt identity, content provenance, extraction history, representation versions and current eligibility. It accepts a common submission format from local or platform interfaces, records a scoped delivery key and assigns a stable receipt ordinal within the user’s stream. A retry with that key returns the same receipt. A conflicting payload under the same key needs reconciliation. Store the source's publication time separately from receipt order.

An accepted submission normally creates one experience. A video, caption source or subtitle sidecar can be linked by immutable asset revision, with source, digest, access scope and rights evidence as available. A user deliberately submitting the same Reel again creates a new submission and experience. The two experiences may reference the same media bytes where access and retention allow. Matching media or text is evidence for reuse or review. Delivery idempotency depends on the event key. Keep intentional repeats visible even when a study or product policy leaves them out of training.

### Observations and representations

Keep original channel outputs and their extraction outcomes available separately from assembled text, subject to permissions and retention. Record source and asset revisions, extractor version and settings, language where available, timestamp or frame position, confidence where produced, and filtering or overlap decisions. Confidence describes the extractor's output and can coexist with transcription errors. A new extraction or assembly creates a new revision. Earlier bundles continue to reference the revisions they used. [Stage 1 pilot](stage1-corpus.md) · [Modality diagnostic](stage1-diagnostic-results.md#what-survived-extraction)

| View | Assembly |
| --- | --- |
| `concat` | Plain blocks for caption, merged speech and on-screen text. |
| `labelled` | Channel blocks with explicit source labels. |
| `temporal` | Interleave speech and OCR using supported source timing. Keep an untimed caption separate. Preserve unknown timing as unknown and make tie-breaking deterministic. |

Prefer `temporal` provisionally where timing supports it. Store the chosen recipe and revision, observation references, transformations and an exact digest of the training view. Record which channel labels or timing cues reach the learner and which tokens receive loss. The fallback for incomplete timing and the treatment of cue tokens remain research choices. [Decision 0003](decisions/0003-open-ended-learning.md) · [Proposed creator baseline](stage1-permissioned-learning-baseline.md#eligibility-and-training-prerequisites)

Record textless, failed, partially extracted and rights-held outcomes explicitly. A successful extraction with no usable text produces no planned exposure in the text-first learner. A failed or disabled channel has its own reason. Retry recoverable failures and preserve the original receipt order for audit. Partial observations can enter the queue only under a policy that permits the surviving channels and records what is missing. A rights hold prevents scheduling until resolved. Diagnostic interpretations, evaluation probes and ordinary chats stay outside the exposure queue. [Decision 0003](decisions/0003-open-ended-learning.md) · [Revised modality protocol](stage1-revised-modality-protocol.md)

### Conceptual relationships

The diagram describes record relationships. `EXPOSURE_ENTRY` names the record from planning to committed consumption. An experience may link multiple asset versions, and assets may be shared by experiences within the permitted access scope. A training job starts from a model version in the user's lineage, whose initial version points to the pinned base. Its checkpoints belong to the job and capture a prefix of the bundle.

```mermaid
erDiagram
    USER ||--o{ SUBMISSION : sends
    SUBMISSION ||--o| EXPERIENCE : yields
    EXPERIENCE }o--o{ MEDIA_ASSET : references
    EXPERIENCE ||--o{ OBSERVATION : has
    EXPERIENCE ||--o{ REPRESENTATION : has
    REPRESENTATION }o--o{ OBSERVATION : assembles
    USER ||--o{ EXPOSURE_ENTRY : owns
    REPRESENTATION ||--o{ EXPOSURE_ENTRY : supplies
    TRAINING_BUNDLE o|--|{ EXPOSURE_ENTRY : orders
    TRAINING_BUNDLE ||--o| TRAINING_JOB : schedules
    TRAINING_JOB ||--o{ CHECKPOINT : commits
    TRAINING_JOB ||--o| MODEL_VERSION : produces
    MODEL_VERSION ||--o{ TRAINING_JOB : starts
    USER ||--o{ MODEL_VERSION : owns
```

## Scheduling and model versions

The store makes eligible exposure entries available in a pending queue for each user. The global scheduler owns dispatch policy, including when to select a user's queue, how to divide limited capacity among users, and when to retry. It selects a queue, reserves its entries and seals a bundle in one transaction. It dispatches whole bundles for individual learners. In the proposed per-user design, users can share the immutable base and tokenizer while each keeps separate adapters, optimiser state and exposure history. Allow one state-mutating job at a time per learner. Decision 0003 leaves the ownership model open. One catalogue with private artifact files can support this boundary. [Decision 0003](decisions/0003-open-ended-learning.md)

Normally one Reel contributes one sequence and one exposure. The compiler checks the configured context limit against the resolved input, including any prefix, separators and end marker. The current research trainer truncates targets. For the proposed product path, record an overflow outcome explicitly. If oversized inputs warrant chunking, use a versioned deterministic rule to create consecutive chunks in order, each with its own exposure entry, parent experience reference and chunk ordinal. Defer chunking until actual overflows justify it.

Freeze the exact representation revisions and order, tokenizer, sequence and masking rules, grant references and manifest digest. Record actual supervised tokens alongside planned and committed exposure counts. Default to receipt order among eligible entries and schedule new eligible exposures for the first baseline. Resolved failures and holds can join a later bundle under an explicit policy for late eligibility. Each sealed bundle retains its original order.

Bind the job to the bundle digest, parent base and adapter, optimiser state and run configuration. A new lineage records how it initialises the optimiser. A checkpoint records adapter, optimiser and required RNG state, plus the exact committed prefix and next ordinal. Check current eligibility at dispatch, checkpoint commit and promotion. Verify persisted artifacts before atomically recording a checkpoint and its consumed prefix. A fresh attempt loads the last verified checkpoint, checks the manifest and resumes at the next ordinal. It may recompute uncommitted steps. A stale attempt cannot advance the recorded prefix or publish a candidate. Missing or inconsistent state leaves the job blocked for reconciliation. [Fresh-process recovery evidence](stage1-diagnostic-results.md#fresh-process-sequential-lora-recovery)

A completed job registers a candidate version linked to its parent, bundle and checkpoint. Compare the candidate with the parent using fixed probes, keep raw outputs under their access policy, and separate descriptive observations from minimum safety and integrity checks. Promotion atomically updates the active serving pointer. Inference needs only the pinned base and selected adapter. Rolling back selects an earlier eligible version for serving and keeps the exposure record intact. Serving rollback and resuming training from an earlier checkpoint are distinct actions. If permission is withdrawn, quarantine affected descendants and reconstruct from a verified clean prefix or the base using still-eligible inputs in their relative order. Keep bundle identity and order auditable with permitted metadata when retention requires deleting payloads. [Withdrawal design](stage1-permissioned-learning-baseline.md#withdrawal-after-an-exposure)

## Example · One Reel

1. A user sends a Reel with a caption. A delivery retry returns the existing submission receipt. The experience links the original video and caption revision.
2. The extractor records a subtitle cue at 1.2 seconds, an overlapping ASR segment and a text overlay first seen at 2.8 seconds. The temporal view keeps the caption untimed, places the cue before the overlay, and suppresses the overlapping speech copy. The raw detections remain separately attributable.
3. The store checks the selected channels' permissions and sequence length. It makes one planned exposure available in the user's queue. When dispatch policy selects that queue, the scheduler seals a bundle and fixes the Reel's position in it.
4. The job consumes the example. Once its checkpoint commits, the entry counts as one exposure. If the process exits after that commit, a new attempt continues at the next ordinal. When the bundle completes, the candidate can be evaluated for promotion.

## Open decisions

| Decision | What remains to settle |
| --- | --- |
| Ownership and isolation | Confirm per-user learned state versus a shared model. Decide how a serving rollback or a held candidate sets the parent for future training. |
| Cadence and accumulation | Choose when to check for work and what makes a bundle ready. Compare an exposure count, a supervised-token threshold and a time trigger against measured costs and queue behaviour. Set bundle size caps. |
| Maximum waiting time | Set the maximum age for eligible work, including what happens below the accumulation threshold or when capacity is unavailable. Decide how long an earlier incomplete extraction can delay later work. |
| Fairness | Choose how users with different arrival rates share capacity. Define tie breakers, concurrency limits and how retries count against a user's turn. |
| Eligibility and representation | Set rules for partial extraction, untimed channels, intentional repeat exposure, cue masking, context limits and overflow. |
| Promotion | Define the minimum safety and integrity gate, who can promote or roll back, and how to handle committed exposures whose candidate is held. |
| Retention and withdrawal | Set separate lifetimes for source media, channel outputs, training views, receipts, bundles, checkpoints, evaluation outputs and backups. Define deletion verification and which metadata can remain after withdrawal. |

## Recommended implementation sequence

1. Establish the local experience store contract with permitted fixtures. Verify receipt deduplication, intentional repeats, channel provenance, and textless and failed outcomes through the existing ingestion path.
2. Build a manually triggered bundle compiler. Verify receipt order, representation digests, eligibility and context checks against the current trainer. Measure how many submissions yield usable exposures and how many tokens they contribute.
3. Add durable checkpoint continuation and model version selection. Exercise fresh-process recovery, interrupted writes, stale attempts, candidate holds and serving rollback on controlled material.
4. Use observed ready-queue sizes, waiting times and running costs to decide cadence, thresholds and fairness. Introduce a simple global dispatcher after those decisions and validate the per-user boundaries before connecting a platform intake.
