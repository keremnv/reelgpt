# Phase 2 corpus feasibility and provenance

29 November 2026 · Source revision for corpus construction: `99325af`

This report covers the three agreed sources for Phase 2 text-first learning: the primary corpus, the end-to-end video ingestion test, and the secondary candidate. The streams built here are **constructed research streams from public Creative Commons material**. They do not represent any real Instagram user's activity.

## Summary

| Source | Role | Outcome |
|---|---|---|
| [common-pile/youtube](https://huggingface.co/datasets/common-pile/youtube) @ `1c521ef3` | Primary learning corpus | **Feasible.** 2 of the shards audited (90,372 records, all CC BY 4.0). 11,317 unique videos ≤ 90 s from 997 channels. Five streams built (1,000 mixed + 4 × 150). |
| [PeerTube](https://joinpeertube.org/en_US/browse-content) via SepiaSearch | End-to-end video ingestion | **Feasible for pipeline testing, but not speech-rich.** 65 creator-download-enabled CC/PD clips; 63 processed (2 corrupt files). Only 19 clips had confident speech. |
| [PleIAs/YouTube-Commons](https://huggingface.co/datasets/PleIAs/YouTube-Commons) @ `9addbabb` | Secondary candidate | **Not used.** No duration field, so "genuinely short" videos can't be selected directly. It also mixes original and machine-translated transcripts. Common Pile's YouTube shards are named `*_youtube_commons.jsonl.gz`, which suggests a curated derivative that carries duration. |

## Common Pile YouTube

**Access and licence.** The shards are public Hugging Face downloads pinned to revision `1c521ef383cf87402cb9a7b999d3032d8107c972`. Every audited record has the licence string `Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/`. Each record keeps its video id, channel id, title, description, tags and publication time, which is enough for CC BY attribution. The dataset card states that the videos were shared under CC BY. We did not independently re-verify each video's licence on YouTube, and that remains a source of licensing uncertainty.

**Schema.** `id, title, description, text, channel_id, published_time, cataloged_time, duration, tags, metadata`. The units for `duration` were checked and are seconds. Non-empty counts across 90,372 rows: `text` 90,074, `description` 85,600, `tags` 77,518. The other fields are always present.

**Duration distribution (shards 00000–00001):**

| Bucket | Records |
|---|---:|
| 0–30 s | 1,521 |
| 30–60 s | 6,052 |
| 60–90 s | 3,744 |
| 90–180 s | 8,806 |
| 180–600 s | 23,955 |
| > 600 s | 46,280 |
| non-positive | 14 |

Short-form material is a minority (12.5% at ≤ 90 s), and is concentrated in 30–90 s rather than under 30 s. In the short pool, the median transcript is 115 words (p05 10, p95 221).

**Language.** This is a lexical heuristic, not a classifier: 79,083 likely English, 1,566 Spanish, 485 German, 36 French, 5,559 non-English or accented, 3,324 short or other Latin-script, 298 empty and 21 non-alphabetic. Unusual and low-information records were left in the pool rather than filtered out.

**Publication years** run from 2007 to 2024, skewed recent (2023: 16,200; 2024 partial: 5,900).

**Biases and limitations.**
- **Channel concentration.** The top 10 channels supply 34.4% of the ≤ 90 s pool. Stream construction limits each channel's contribution (100–105 distinct channels per 150-item stream; 639 channels in the 1,000-item mix).
- **Register skew.** CC BY uploads lean towards educational, institutional and explainer content, and sound like lectures. Informal vlogs and humour exist but are rarer than on mainstream short-video platforms.
- **Not Instagram.** These are YouTube Shorts-length CC uploads, often with a `#shorts` title. Their style, topics and demographics are not those of a ReelGPT user's sent reels.
- **ASR transcripts.** The `text` field is an automatic transcript. Punctuation and casing reflect the transcriber, not the speaker.
- **Coverage.** We audited 2 of the shards. The duration and channel figures describe those shards, not the whole dataset.

**Reproducible audit sample.** Thirty records drawn with a fixed seed are stored in `common-pile-audit.json → reproducible_audit_sample_30`, with id, channel, date, duration, licence, title and transcript preview. They include an SCP fiction short, a lab-methods explainer and others. All are short, real and attributable.

### Constructed exposure streams

All streams draw from the ≤ 90 s pool with no generated dialogue. Selection uses transparent lexical indicators (regexes in [`audit_common_pile.py`](../experiments/phase2/audit_common_pile.py)) and a channel-diversity cap. The streams are disjoint where stated.

| Stream | Purpose | Records | Channels | Duration min/med/max (s) | Words min/med/max |
|---|---|---:|---:|---|---|
| `cp-mixed-1000` | Heterogeneous mixed-interest stream (longitudinal 500/1000) | 1,000 | 639 | 6 / 55 / 90 | 3 / 128 / 381 |
| `cp-register-informal` | Informal vlog / monologue / humour register | 150 | 105 | 16 / 56 / 90 | 20 / 170 / 280 |
| `cp-register-formal` | Formal lecture / explainer / institutional register | 150 | 100 | 22 / 60 / 90 | 55 / 149 / 269 |
| `cp-topic-tech` | Tech / gaming / coding topic (food excluded) | 150 | 101 | 11 / 58 / 90 | 23 / 146 / 264 |
| `cp-topic-food-diy` | Food / home / DIY topic (tech excluded) | 150 | 100 | 11 / 58 / 90 | 21 / 142 / 267 |

Each stream directory has `corpus.jsonl` (original transcript, title, description, channel id, publication time, duration, licence) and an immutable `manifest.json` with SHA-256. The register streams are selected to differ in style while drawing on mixed topics, and the topic streams are selected on topic regardless of register. This separation is only partial, because natural material confounds the two (for example, tech shorts lean explanatory). This confound is considered in the results discussion.

## PeerTube

**Access.** Discovery used the documented [SepiaSearch](https://sepiasearch.org/api/v1/search/videos) API with duration and licence filters, and each video's origin instance API. The total of matching short CC videos was 39,593. Videos were downloaded only where the creator had enabled downloads (`download_enabled == true`); 10 download-disabled candidates were skipped and nothing was circumvented. A further 19 were skipped for licence or size, and 21 failed with network errors.

**Corpus.** 65 videos downloaded (210 MB) from 31 federated instances and 48 channels. Licences: Attribution 16, Attribution-ShareAlike 27, CC BY 4.0 5, CC BY-SA 4.0 6, Public Domain Dedication 9. 21 came with creator-supplied WebVTT captions. 2 files were truncated at the origin (`moov atom not found`); they are logged in `stage-errors.json` and excluded, leaving **63** ingested.

**Speech content (honest finding).** Ingestion used FFmpeg, `openai/whisper-small` @ `973afd24` on an L4 and `rapidocr-onnxruntime==1.4.4`. Whisper kept confident speech for only **20** clips. It rejected 38 as `no_confident_speech_detected` (music, screencasts, ambient), 4 had no audio stream and 1 was below the silence threshold. Every clip carries creator text (title or description, and captions where provided), 42 have on-screen text, and 19 include a speech channel. Median training text is 55 words (8–611). **The PeerTube catalogue is good for end-to-end pipeline testing and the representation comparison, but it is not a speech-rich conversational corpus.** It should not replace Common Pile for learning.

**Provenance.** Each record keeps, separately: the raw media hash and probe data; raw ASR segments with confidence and detected language; raw OCR boxes per frame; creator captions; and the final training representation. The final representation comes in three variants (`concat`, `labelled`, `temporal`). Attribution fields are `instance, channel, account, url, uuid, license, published_at`. Raw videos and staged audio stay in untracked local storage (`.local/`) and are not committed.

**Known ingestion defect.** When Whisper rejects a clip's speech, the record's `language` still takes Whisper's detected language instead of the creator-declared language. This produced spurious labels on 14 of 63 records (for example, an English LibreOffice promo labelled `km`, French clips labelled `br`). The manifest's `language_counts` (`km`, `si`, `haw`, `nn`, `br`) are therefore unreliable, and `provenance.language` should be used instead (en 37, fr 10, es 10, de 5, bg 1). It was not fixed in this phase because the corpus hash is pinned by the experiment matrix. The fix is to fall back to the declared language when ASR is filtered.

## Ingestion fidelity changes

[`reelgpt/ingest.py`](../reelgpt/ingest.py) was reviewed and extended under the "faithful transformation, not interpretation" principle:

- Single-word, emoji-only and punctuation-only captions are kept.
- Genuine repetition inside speech (emphatic "no no no", repeated hooks) is kept. Only cross-channel duplicates of the same event are collapsed: subtitle vs ASR within a time window, persistent OCR overlays, and speech echoed in burned-in text.
- Short on-screen text such as `POV`, `10/10` or `W` is kept.
- Raw extraction (ASR segments, OCR frames, timings) is stored separately from the training text.
- Three training representations are produced for comparison: `concat` (simple concatenation), `labelled` (source-labelled channels) and `temporal` (time-ordered, interleaved). They are compared on the PeerTube subset in Stage C (`peertube-{concat,labelled,temporal}`).
- A corrupt media file is now logged and skipped instead of aborting the batch.

Regression tests: `tests/test_phase2.py`, `tests/test_longitudinal.py`.
