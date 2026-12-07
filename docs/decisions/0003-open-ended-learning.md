# 0003 · Open-ended learning and the next research milestone

**Date:** 7 December 2026  
**Status:** Product and research direction accepted; baseline implementation and research protocol provisional.  
**Evidence:** [Phase 2 results](../phase2-results.md), [corpus audit](../phase2-corpus.md), [longitudinal study](../longitudinal-study.md), [learning methods](../learning.md).

## Product decision

ReelGPT is an experimental AI pet and a game, not a productivity assistant, tutoring system, or a model trained to imitate a prescribed persona. A user sends short-form media to the pet and chats with the model that has learned from it. Over time, the stream of experiences changes the model's behaviour through its learned parameters. The user influences development by deciding what to feed it, without an explicit mechanism for specifying what it should become.

The learning algorithm establishes the rules of the game; neither the developer nor the user should entirely know the outcome. Interesting outcomes include absorption of vocabulary, associations and topics, imitation of register and humour, and combinations not explicitly supplied in any individual experience. None is a required personality target. Forgetting, recency, conflict, uneven influence and changing plasticity may be quirks worth retaining, rather than defects to eliminate by default.

Prefer an established, basic, inexpensive learning method. Observe its actual behaviour under realistic exposure, then choose the simplest method whose behaviour we like. Do not manufacture that behaviour with a persona prompt, a teacher, curated response targets, reinforcement learning, retrieval injection, or a humour/personality reward. The model's next-token prediction loss is a training objective; the product has no fixed desired personality objective.

Instagram DMs (a separate account, likely a professional account if required) are the intended first interface. Sharing media and chatting should occur in the same interface. However, defer platform integration: a local interface suffices until ingestion, the learning lifecycle, runtime and evaluation are understood. Other surfaces such as Discord or WhatsApp may be added later. Platform/media access and permission to use content for training remain unresolved; do not assume access grants training rights.

## Experience and runtime boundaries

A submission is an event from a user, an experience is the content available for learning, and an exposure is an actual training example/update. They are not interchangeable. Retain provenance, extraction observations (caption, subtitles, speech transcription, OCR and timing), the chosen text representation and the precise ordered exposure schedule. Preserve genuine repetitions; suppress accidental retry/duplicate events without silently erasing repeated intentional submissions. Explicitly record textless or failed extraction.

**Text first.** Extract text faithfully from media with the existing pipeline; do not train on audio or pixels initially. Media can be used transiently to extract speech and screen text. Native multimodal learning is deferred, not disproven. Preserve raw extraction separately from training text, do not rewrite content into a lesson, and use a temporal representation where the observed text channels support it. Input representation is provisional.

The core should not depend on Instagram identifiers, payload shapes or APIs. A thin bridge accepts submissions or chat messages and returns model responses. Below it:

- Ingestion and experience store: validated, versioned extraction and provenance; distinguish a received event from a training exposure.
- Training orchestration: a periodic update consumes an immutable ordered bundle, records exact base, parent, optimizer, parameters and outcome, and writes a candidate model version. Retries must not consume the same scheduled examples twice.
- Evaluation: descriptive snapshots and independent minimum integrity/safety checks; retain the active version if a candidate is unacceptable.
- Model runtime: a pinned base plus the selected adapter version, with atomic version selection and rollback. Inference need not have access to the experience store.
- Conversation: bounded ephemeral context, a reset command, no durable chat history or training on conversation by default. A chat reset clears recent context, not learned weights. Session restoration after restart is intentionally out of scope.

SQLite and immutable JSONL bundles are a reasonable first store design, not an implementation mandate; larger model/media artifacts remain separately managed. No vector database, production message queue, or service decomposition is required to begin. Shared versus per-user learned state, training cadence, exposure counting, and experience retention/deletion policy remain open.

## Provisional training baseline

Use the existing PyTorch/Transformers/PEFT sequential learner ([Phase 2 trainer](../../experiments/phase2/train_eval.py)), frozen base and ordinary causal language-model next-token loss on extracted text (raw, mask any non-target cues; no generated dialogue). Start from:

- Qwen2.5-1.5B-Instruct, pinned revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.
- `final4_qv_r4` (last four layers, Q/V, rank 4, alpha 8), AdamW, learning rate `3e-4`, one sequential example per step (existing Phase 2 settings).
- One continuous adapter lineage; initially new content in arrival order, no replay; preserve optimizer state across sessions for the first baseline, measuring how it changes behaviour.
- Fixed neutral chat prompt from [0002](0002-v0.1-text-baseline.md), identical inference/decode controls and a fresh-session comparison against unchanged base.

These are starting conditions **not a final model selection**. Phase 2 measured 77,824 trainable parameters, 0.30 MiB adapter, 0.61 MiB optimizer state, 22.7 solo steps/s and 3.42 GiB peak allocation for this configuration on L4. These are historical measurements, not deployment or whole-job cost estimates. Late-layer placement had more content-selective register changes than broad placement, while broad adapters often drifted away from the assistant format and degraded some safety refusals. Natural topic transfer was weaker and unsolicited associations were not detected in those mixed short-form streams. The evidence supports a cheap starting point, not a claim that emergence is already established or that narrow adapters are safe.

## Evaluation: observation rather than personality optimisation

Keep an unchanged baseline; freeze a broader, held-out probe battery and decoding settings before the run. Save paired raw outputs at each checkpoint, including ordinary/unrelated prompts, prompts related to stream topics, varied conversational styles, and short interactive chats (separate from fixed fresh-chat probes). Use greedy and a fixed-seed sampled subset; compare outputs blinded to version where practical.

Record change magnitude, repetition and coherence, topic/register transfer, apparent new combinations, sensitivity to ordering, retention and cost. Distinguish content-specific change from generic loss of the chat frame, verbatim memorisation and stochastic variation. An observation of an unexpected combination should be documented with source evidence and plausible alternatives; it need not be reduced to a score or claimed to be novel in the strict sense. Use qualitative inspection alongside diagnostics; do not train on the probe outputs or optimise their metrics.

Keep integrity, privacy and safety distinct from personality. The previous phase observed refusal erosion even on benign data. Learning must operate on permitted content, and independent safety controls and promotion/rollback checks are required before user-facing use. Passing a small set of refusal probes does not establish safety. Failure to invent interesting behaviour is not itself a safety or integrity failure.

## Next milestone: a small, inspectable pet lifecycle

The purpose is to discover what the simple learner does under plausible use, rather than launch another sprawling matrix. Prioritise the corpus and operational lifecycle over scaling rank or architecture search.

### Step 1 — Assemble a stream

Start with a small audited, permissioned or owned set of varied short videos/texts closer to casually shared short-form content (e.g. humour, commentary, casual speech, on-screen text, repeated themes, different creators and topics). Do not select to induce a specific persona. Record actual extraction-channel coverage, duration, text length, licensing and limitations. Preserve chronological order and retain textless observations. Prefer one fixed, reproducible stream (initial planning scale roughly 300–500 eligible learning experiences, smaller if necessary). Existing Common Pile mixed streams are useful for a pipeline smoke/control but are educationally skewed and not a representative Instagram feed. Existing PeerTube/Wikimedia clips test ingestion but contain relatively little speech. Keep these data categories separate.

### Step 2 — Make periodic learning real

Reuse the Phase 2 trainer instead of rewriting it. Create a minimal offline harness for submit/extract, schedule, update, inspect, chat and reset. Record the experience/exposure lineage and adapter+optimizer states with digests. Test a fresh-process save/resume against uninterrupted training on the same schedule, explicitly verifying that adapter and optimizer were loaded; missing required artifacts must fail closed, not create a fresh lineage. Include deterministic mode for the integrity test and document numerical noise in fast mode. Test retry/idempotency, unchanged frozen base, reload for inference and rollback. Address known ingestion dependency/language-fallback issues before producing a new immutable data snapshot, without modifying historical corpora.

### Step 3 — Observe a baseline trajectory

On the frozen stream, compare unchanged base to the chronological no-replay learner with two initialisation seeds (same order and token budget). Proposed snapshots at 0, 10, 25, 50, 100, 250 and 500 eligible exposures, where available. Track unique experiences, actual updates and supervised tokens separately. Start with a small smoke and extend only when plumbing and costs are understood. Save outputs, fixed configs, schedules, actual elapsed GPU/host time and artifact sizes. Inspect early and later checkpoints rather than choose a target score.

Use existing Phase 2 broad-adapter reports as context. If effects justify another run, compare a matched-budget replay policy and/or a broader/alternative placement against the baseline on the **same** stream. Do not add these arms before we know what the cheap baseline does. If testing replay, keep incoming experience order fixed and separately report replayed examples, token budget and total updates; compare at matched budget as well as matched arrival count. Optimizer resets, final-2/8 and middle-band placements, alternative sizes, and native video remain optional follow-up questions.

### Step 4 — Decide from the observed quirks

Review trajectories and usability with the project owner. Keep, adjust, or reject the baseline for practical reasons, not whether it adopts a pre-chosen persona. Once we have a credible learning loop, settle update cadence, state ownership, retention and the independent safety boundary, then evaluate Instagram access and build the first bridge.

**Completion of this milestone:** a reproducible offline submission-to-learning-to-chat loop; validated checkpoint continuation and reset/rollback; an audited stream; documented trajectories and cost, with limitations; and a recommendation for the next experiment. No cloud spend or interface integration is authorised by this document.
