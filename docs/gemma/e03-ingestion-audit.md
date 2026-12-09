# E03 · Ingestion, observations and deduplication

9 December 2026 · [Decision 0003](../decisions/0003-open-ended-learning.md) · [Experience store design](../experience-store.md)

The audit replayed assembly on all 63 checksum-matched PeerTube records and inspected 20 purposively sampled records. The sample covers caption-only items, subtitle and ASR overlap, retained speech without OCR, OCR without retained speech, persistent overlays and multi-channel screen recordings. It supports inspection of failure modes. It does not estimate population-wide extraction accuracy. All work used stored outputs on CPU. [Per-record audit](../../results/gemma/e03/audit.json) · [PeerTube archive manifest](../../corpora/phase2/peertube-ingested/manifest.json)

## Observation-to-representation path

ASR cleanup filters runaway outputs and attempts to trim overlapping decoder chunks. The merger combines parsed subtitle cues with accepted ASR and suppresses apparent speech echoes. OCR filters individual detections, groups repeated frames and suppresses apparent speech echoes. The assembler selects a cleaned caption, merged speech and grouped OCR, then renders the selected observations into training text. The training_text field historically points to concat. The record preserves raw and filtered observations separately. [Ingestion implementation](../../reelgpt/ingest.py)

| Archived evidence across 63 experiences | Count |
| --- | ---: |
| Caption only / caption and OCR / caption and speech / all three | 15 / 29 / 6 / 13 |
| Parsed subtitle cues / accepted ASR segments | 100 / 23 |
| ASR segments suppressed as subtitle echoes | 2 |
| Raw OCR detections / retained groups before assembly | 1,855 / 1,171 |
| Persistent OCR groups / detected OCR speech echoes | 143 / 2 |

The downloaded subset originally had 21 sidecars, while only eight archived records have parsed subtitle cues. The Stage 1 parser fix recovered cues in later pilot extraction. The exact E02 archive therefore includes its original subtitle coverage. Every archived PeerTube record has a caption. The OCR-only fixture demonstrates that useful text remains usable when speech and caption are absent. Caption-only items such as pt-065 stay recorded, and the ingestion outcome leaves exposure decisions to the study or future scheduler. [Stage 1 extraction review](../stage1-corpus.md)

## Observed suppression and misses

| Case | What happened |
| --- | --- |
| pt-021, overlapping subtitle and ASR | One late coarse ASR segment repeated words already present in two time-aligned caption cues. Fusion removed the ASR echo and retained both distinct subtitle cues. The final assembler kept the creator caption, which contains the lyrics. This preserves wording while losing timing and repeated-event structure in the rendered input. |
| pt-047, overlap and neighbouring differences | Subtitle fusion suppressed one short ASR tail and OCR filtering removed two apparent speech echoes. Later, assembly removed both “Provider type integer” and “Provider type string” after seeing “Type”. These UI labels convey different information. |
| pt-003, partial containment | Seeing the one-word OCR item “scale” suppressed a subsequent instruction about scaling a rectangle outside the scene size. The later observation adds an action and an object that the short string does not express. |
| pt-005 and pt-006, short name inside longer text | An earlier short reference to the service or product name suppressed a later text line with additional information. Both candidate lines had survived OCR grouping. |
| pt-049, persistent overlay | Multiple frames contained the same development-version overlay. The group kept one entry with three frame hits and the first and last observed time. This removes repeated sampling of an apparent persistent label. |
| pt-014, missed OCR echo | Several frames recorded different spellings of the same apparent product name. The OCR grouper retains these variants because token overlap cannot equate one-word OCR misspellings. Merging variants automatically could also erase real neighbouring names. |
| pt-012 and pt-032, historical ASR decoder artifacts | Accepted archival output contains runs of Khmer combining marks. Word normalisation discards those marks before the repeated-character check. pt-012 carried the fragment into merged speech and the training view. pt-032 kept it in the fused observation but later removed the assembled speech channel. The current guard flags accepted archival segments in four records. |
| pt-043 and the nonoverlapping-repeat control | Subtitle-only speech survives absent accepted ASR. Repeated words remain in the evidence. The controlled test also preserves the same short phrase in two nonoverlapping ASR chunks. |
| Missing or unreliable timing | The compared archive had start times for all merged speech and OCR groups. Legacy assembly coerces missing starts to zero. Legacy speech matching can fall through to global containment when valid times disagree. Those are code-path findings. The E02 renderer keeps unknown placements untimed. An ASR window start or OCR sampling time remains a coarse observation time. |

## Targeted changes and consequences

New ingestion measures approximate containment over the **candidate's** tokens when comparing it with earlier selected text. This protects a longer observation from a shorter keyword while preserving the existing exact-match rule and the 0.85 threshold for candidates covered by earlier text. Reassembly of the same archived observations changed 12 text views and retained 88 additional OCR groups, from 1,054 to 1,142. Fused speech selection stayed at 57 segments. Some recovered OCR is still noisy. This comparison isolates the assembly change and uses the same archived extracted observations.

The runaway filter now checks repeated characters before stripping combining marks as well as after normalisation. It rejects the known combining-mark failure and retains controls with ordinary Khmer text and genuine short repetition. More general fixes for semantic matching, interval alignment and OCR identity need source-aligned examples of their own. The E02 compiler explicitly reproduces historical containment to keep all four arms on the same frozen archive. [Ingestion tests](../../tests/test_ingest.py) · [E02 representation protocol](e02-representations.md)

```sh
.venv/bin/python -m experiments.gemma.e03.audit .local/gemma-e03-audit-check.json
cmp .local/gemma-e03-audit-check.json results/gemma/e03/audit.json
```
