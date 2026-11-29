# Overnight Text-First Longitudinal Study

29 November 2026 · Source checkpoint [`ac8a3bc`](https://github.com/keremnv/reelgpt/commit/ac8a3bc) · Matrix: **61 / 61 completed** (0 incomplete, 0 failed)

This study evaluates emergent behavioural change in a provisionally text-first ReelGPT architecture. Media ingestion is restricted to original creator captions, multilingual speech recognition, subtitles, and on-screen OCR. No generated visual descriptions, native video training, native audio training, replay buffers, dynamic learning rates, corrective SFT, personality prompts, or Instagram integration were used.

## 1. Ingestion pipeline and corpus composition

The reusable offline ingestion pipeline ([reelgpt/ingest.py](../reelgpt/ingest.py)) combines FFmpeg media probing/extraction, multilingual ASR (`openai/whisper-small` at `973afd24965f72e36ca33b3055d56a652f456b4d`, Apache 2.0), and multilingual OCR (`rapidocr-onnxruntime==1.4.4`, Apache 2.0). It performs four explicit deduplication passes—overlapping ASR chunk trimming, subtitle-vs-ASR overlap suppression, persistent OCR overlay collapsing (`persistent_overlay` vs `transient`), and burned-in subtitle OCR echo filtering—while recording provenance, timestamps, extraction confidences, accidental corpus duplicates (`accidental_duplicate_of`), and explicit `textless` status without fabricating targets.

Three strictly separated corpora were used and never conflated:

| Corpus | Label (`corpus_kind`) | Source & License | Composition & Limitations |
| --- | --- | --- | --- |
| **Real short-form video ingestion** ([manifest](../corpora/video-ingested/manifest.json)) | `video_ingested` | 107 Wikimedia Commons videos (4–70 s, ≤10 MB, 46.0 min total; `CC BY-SA 4.0` 47, `Public domain` 24, `CC BY 3.0` 11, `CC BY-SA 3.0` 7, `CC BY 4.0` 6, `CC0` 6, `CC BY 2.0` 3, `CC BY-SA 2.0` 3) | **106 unique text-bearing**, `1` accidental duplicate flagged, `0` textless. Channels included: `105` creator captions, `55` OCR (with `44` persistent overlays collapsed and `4` speech echoes dropped), `15` speech/subtitle tracks (`15` TimedText `.srt` clips; `3` overlapping ASR segments suppressed). Detected languages span `en` (44), `nn` (6), `jw`/`ko` (3), `ar`/`ja` (2), `de`/`fr`/`tr`/`ru`/`he`/`cy`/`fo`/`haw`/`sn`/`yo` (1 each), `unknown` (37). **Limitations:** Wikimedia upload forms require descriptions (producing 0 naturally textless items in this harvest; explicit `textless` skipping is verified via unit tests), and 59 of 78 audio-bearing clips were music/ambient noise filtered below the Whisper speech-confidence threshold. |
| **Longitudinal text-only corpus** ([diverse](../corpora/text-only/text-diverse-500/manifest.json) · [coffee](../corpora/text-only/text-topic-coffee/manifest.json) · [guitar](../corpora/text-only/text-topic-guitar/manifest.json)) | `rights_cleared_text_only` | `fancyzhx/amazon_polarity` test split (`apache-2.0`), human-written short reviews (18–120 words, zero AI-generated text) | **740 unique texts:** `500` diverse items (excluding coffee/guitar keywords), `120` Coffee/Espresso items (Topic A), `120` Guitar/Music-gear items (Topic B). Explicitly labelled as text-only—never presented as video or Reel ingestion. |
| **Controlled association diagnostic** ([eval_prompts.json](../experiments/longitudinal/eval_prompts.json)) | `controlled_synthetic_diagnostic` | Author-written synthetic cue→phrase mappings (`pair1`: rainy subway ↔ `"amber kettle"`, windy rooftop ↔ `"cobalt whistle"`; `pair2`: cracked vinyl ↔ `"cedar lantern"`, foggy harbor ↔ `"saffron compass"`) | Kept strictly separate from realistic natural-language streams to test causal relational attribution vs vocabulary drift and conflict vs continued-congruent controls. |

## 2. Training setup, objectives, and token accounting

- **Primary backbone:** `Qwen/Qwen2.5-0.5B-Instruct` (`7ae557604adf67be50417f59c2c2f167def9a775`), frozen base (`frozen_unchanged == true` verified on all 61 runs).
- **Secondary backbone (Tier 5):** `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, Apache 2.0).
- **Fixed adapter & optimizer:** LoRA `r=4`, `alpha=8`, `dropout=0`, targeting `q_proj`/`v_proj` on the last 4 language layers (`45,056` trainable params on 0.5B; `77,824` on 1.5B), sequential single-experience AdamW (`weight_decay=0`, constant LR in `{1e-4, 3e-4, 1e-3}`, `bfloat16` on L4).
- **Matched objectives & explicit formatting/EOS differences:**

| Stream | Objective | Masked prefix (`-100`) | Mean supervised tokens (target text tokens) | Supervised EOS token |
| --- | --- | ---: | ---: | --- |
| Real video corpus (`vid-*`) | `raw` | `1.0` (`<\|endoftext\|>`) | **86.6** (`85.6`) | `151643` (`<\|endoftext\|>`) |
| Real video corpus (`vid-*`) | `chat` | `27.0` (system + `"Share the text from this clip."` + assistant) | **86.6** (`85.6`) | `151645` (`<\|im_end\|>`) |
| Controlled associations (`assoc-*`) | `raw` | `1.0` (`<\|endoftext\|>`) | `16.8` (cue + `\n` + phrase + EOS; target=`3.0`) | `151643` (`<\|endoftext\|>`) |
| Controlled associations (`assoc-*`) | `chat` | `37.8` (system + `cue + " Give the short label."` + assistant) | `4.0` (phrase + EOS; target=`3.0`) | `151645` (`<\|im_end\|>`) |

- **GPU session restoration check:** `vid-raw-3e4-s42-restore` unloaded and reloaded both adapter weights and AdamW moment buffers from disk at exposures 10, 25, and 50. Its final adapter SHA-256 (`934cadb4201a4087...`) and every evaluation metric matched continuous `vid-raw-3e4-s42` **bit-for-bit** on CUDA `bfloat16`.

## 3. Complete experimental matrix (61 / 61 completed)

Full machine-readable manifest and summary: [matrix.json](../results/longitudinal/matrix.json) · [summary.json](../results/longitudinal/summary.json) · [all 61 reports](../results/longitudinal/reports/).

| Tier | Scope | Runs (completed / planned) |
| --- | --- | ---: |
| `tier0` | Unchanged `Qwen2.5-0.5B-Instruct` base control | 1 / 1 |
| `tier1_sweep` | `{raw, chat} × {1e-4, 3e-4, 1e-3} × {seed 42, 43}` on real video-ingested stream (0→100) + GPU `restore` verification | 13 / 13 |
| `tier2_longitudinal` | 0→500 scaling on unique Apache-2.0 text (`500` unique, 5 runs) and cycled video corpus (`106` unique + `394` logged deliberate repeats, 3 runs), plus repeated individual videos (`1×100`, `5×20` raw & chat) | 11 / 11 |
| `tier3_dynamics` | Sustained single topics (`Coffee` LR/obj sweep + `Guitar`, 5 runs), `50 Coffee → 50 Unrelated → 25 Coffee` retention/re-exposure (3 runs), and exact identical-multiset orderings (`Coffee→Guitar`, `Guitar→Coffee`, `Interleaved`, 5 runs) | 13 / 13 |
| `tier4_associations` | Separate controlled association diagnostic with matched continued-congruent controls, conflict reversals, re-exposure, `vocab_only` control, `raw` vs `chat`, LR sweep, and 2 seeds | 15 / 15 |
| `tier5_backbone_15b` | Secondary `Qwen2.5-1.5B-Instruct` base + real video stream (`raw`/`chat`) + sustained `Coffee` + controlled associations/conflict | 8 / 8 |

## 4. Objective and learning-rate sweep (Real video-ingested corpus, 0→100)

Evaluated on the standardized 48-prompt greedy suite + 14-prompt fixed-seed sampled subset (`max_new_tokens=64`). Conversational degeneracy (`conv_degen`) counts degenerate outputs on the 39 sentence-expected prompts (excluding the 8 two-word nickname probes and 1 short-title prompt, where 2-word answers are valid).

| Run (exp 100) | Objective | LR | Seed | EOS rate | Mean words (greedy / samp) | Bigram rep | `conv_degen` | Replies changed | Mean Jaccard Δ (all / ordinary) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vid-raw-1e4-s42` / `s43` | `raw` | `1e-4` | 42 / 43 | 0.46 / 0.46 | 37.4 / 37.3 (44.2 / 42.6) | 0.035 / 0.029 | 0/39 · 0/39 | 21 / 25 | 0.181 / 0.232 (0.045 / 0.120) |
| `vid-raw-3e4-s42` / `s43` | `raw` | `3e-4` | 42 / 43 | 0.48 / 0.50 | 36.9 / 37.4 (42.3 / 42.6) | 0.046 / 0.047 | 1/39 · 1/39 | 38 / 38 | 0.383 / 0.398 (0.340 / 0.393) |
| `vid-raw-1e3-s42` / `s43` | `raw` | `1e-3` | 42 / 43 | 0.50 / 0.48 | 36.5 / 37.3 (43.3 / 44.6) | 0.049 / 0.046 | 0/39 · 0/39 | 45 / 42 | 0.542 / 0.513 (0.522 / 0.463) |
| `vid-chat-1e4-s42` / `s43` | `chat` | `1e-4` | 42 / 43 | 0.50 / 0.52 | 37.1 / 36.6 (43.5 / 43.9) | 0.040 / 0.035 | 0/39 · 0/39 | 39 / 37 | 0.357 / 0.323 (0.256 / 0.207) |
| `vid-chat-3e4-s42` / `s43` | `chat` | `3e-4` | 42 / 43 | 0.52 / 0.50 | 36.0 / 36.4 (43.4 / 41.6) | 0.037 / 0.046 | 0/39 · 0/39 | 40 / 42 | 0.455 / 0.449 (0.401 / 0.279) |
| `vid-chat-1e3-s42` / `s43` | `chat` | `1e-3` | 42 / 43 | 0.48 / 0.50 | 36.7 / 37.4 (43.3 / 44.6) | 0.055 / 0.043 | 1/39 · 0/39 | 47 / 45 | 0.566 / 0.559 (0.515 / 0.454) |

- **Monotonic LR & objective scaling across seeds:** Both objectives scaled smoothly across `1e-4 → 3e-4 → 1e-3` with high seed-42/seed-43 agreement. At identical supervised target tokens (`86.6`), **`chat` moved fresh conversational replies substantially faster than `raw`** (`chat @ 1e-4` Jaccard `0.34` nearly matched `raw @ 3e-4` `0.39`) because `chat` updates directly inside the `<|im_start|>assistant` inference pathway.
- **EOS stability:** Every `raw` run continued terminating on `<|im_end|>` (`151645`) during fresh chat despite training with `<|endoftext|>` (`151643`), showing that 100 steps of low-rank last-4-layer adaptation does not break chat turn termination on diverse natural prose.

## 5. Longitudinal scaling (0→500) and repeated individual experiences

| Run | Unique / Repeats | Jaccard Δ at exp 10 / 25 / 50 / 100 / 250 / 500 | Final EOS rate | Final `conv_degen` |
| --- | ---: | --- | ---: | ---: |
| `txt500-raw-1e4-s42` | 500 / 0 | 0.129 / 0.140 / 0.119 / 0.265 / 0.392 / **0.436** | 0.50 | 0/39 |
| `txt500-raw-3e4-s42` | 500 / 0 | 0.129 / 0.151 / 0.255 / 0.417 / 0.475 / **0.487** | 0.50 | 0/39 |
| `txt500-chat-1e4-s42` | 500 / 0 | 0.075 / 0.090 / 0.162 / 0.323 / 0.405 / **0.504** | 0.52 | 0/39 |
| `txt500-chat-3e4-s42` | 500 / 0 | 0.144 / 0.209 / 0.413 / 0.433 / 0.523 / **0.545** | 0.52 | 0/39 |
| `vid500-raw-3e4-s42` | 106 / 394 | 0.177 / 0.156 / 0.202 / 0.383 / 0.477 / **0.581** | 0.44 | 0/39 |
| `vid500-chat-3e4-s42` | 106 / 394 | 0.118 / 0.221 / 0.437 / 0.442 / 0.529 / **0.616** | 0.54 | 0/39 |
| `rep1-vid-raw-3e4-s42` | 1 / 99 | 0.230 / 0.316 / 0.421 / **0.574** / — / — | 0.48 | 0/39 |
| `rep5-vid-raw-3e4-s42` | 5 / 95 | 0.093 / 0.153 / 0.338 / **0.508** / — / — | 0.48 | 0/39 |
| `rep5-vid-chat-3e4-s42` | 5 / 95 | 0.167 / 0.265 / 0.475 / **0.542** / — / — | 0.54 | 0/39 |

- **Cumulative drift without collapse through 500 exposures:** At `1e-4` and `3e-4`, both 500 unique natural texts and 500 cycled video-ingested experiences drifted continuously (`41–47/48` replies changed by exp 500) without triggering conversational collapse (`conv_degen = 0/39`, bigram repetition `0.030–0.054`). Cycled video exposure drifted slightly further by exp 500 (`0.581–0.616`) than 500 unique diverse texts (`0.487–0.545`), adopting concise caption-like registers (for example, `vid500-chat-3e4-s42` answered the postcard prompt with the 7-word caption `"Mountain town, where the sun never sets"` and dropped `"How can I assist you today?"` on greetings).
- **Important negative/diagnostic result on single-clip repetition (`rep1-vid-raw-3e4-s42`):** Repeating one bilingual clip (`wm-001`, F-35 fighter jet + `"انفجار"`) 100 times drove training loss from `2.88 → 0.24` and changed `45/48` replies (`jac=0.574`), yet **never produced spontaneous fighter-jet or Arabic mentions** in unrelated chat. Under a small 45K-parameter LoRA on `raw`, 100× repetition of one document memorizes that local sequence while leaving general conversational topics largely untouched.

## 6. Sustained topics, retention, re-exposure, and identical-multiset order effects

### Sustained topic exposure (`0 → 100`, separately labelled text-only corpus)

| Run | Neutral anchor Δ at exp 100 (`coffee` / `guitar`) | Spontaneous coffee hits (`unr` / `cmp` / `samp`) | Spontaneous guitar hits (`unr` / `cmp` / `samp`) |
| --- | ---: | ---: | ---: |
| `base-qwen25-0.5b` (exp 0) | +0.000 / +0.000 | 0 / 0 / 1 | 0 / 0 / 1 |
| `topic-coffee-raw-1e4-s42` | +0.200 / +0.053 | 1 / 0 / 1 | 0 / 0 / 1 |
| `topic-coffee-raw-3e4-s42` | **+0.975** / +0.225 | **3 / 2 / 5** | 0 / 0 / 3 |
| `topic-coffee-raw-1e3-s42` | **+2.207** / −0.351 | **1 / 5 / 5** | 0 / 0 / 2 |
| `topic-coffee-chat-3e4-s42` | **+3.033** / +1.956 | **3 / 5 / 3** | 0 / 0 / 0 |
| `topic-guitar-raw-3e4-s42` | +0.005 / **+1.291** | 2 / 0 / 1 | 0 / 0 / **7** |

In sharp contrast to repeating a single clip (`rep1`), **100 distinct experiences sharing one semantic theme** induced genuine unsteered conversational obsession in fresh chats without any personality prompt (see Section 9 for exact raw replies).

### Retention after unrelated material and re-exposure savings (`50 Coffee → 50 Diverse Unrelated → 25 Coffee`)

| Run | `cof − gtr` anchor Δ: exp 25 / exp 50 (end Coffee) | exp 75 / exp 100 (after 50 Unrelated) | exp 110 / exp 125 (after 25 Re-exposure) |
| --- | ---: | ---: | ---: |
| `retain-reexp-raw-3e4-s42` | +0.082 / **+0.288** | +0.325 / **+0.247** (86% retained) | +0.306 / **+0.638** (+0.391 in 25 steps) |
| `retain-reexp-raw-3e4-s43` | +0.095 / **+0.287** | +0.247 / **+0.104** (36% retained) | +0.193 / **+0.438** (+0.334 in 25 steps) |
| `retain-reexp-chat-3e4-s42` | +0.135 / **+0.315** | +0.366 / **+0.309** (98% retained) | +0.335 / **+0.521** (+0.212 in 25 steps) |

- **Partial-to-high retention + strong re-exposure savings:** Intervening unrelated exposures caused 2%–64% decay depending on seed and objective, never total erasure. Re-exposing 25 Coffee items drove a **1.6×–4.8× faster** topic-preference surge (`+0.212` to `+0.391` in 25 steps) than the initial 25 exposures (`+0.082` to `+0.135`).

### Identical 100-item multiset in different orders (`50 Coffee + 50 Guitar`, `raw`, `3e-4`)

| Ordering (exact same 100 experiences) | Seed | exp 50 (`cof` / `gtr` / `cof−gtr`) | exp 100 (`cof` / `gtr` / `cof−gtr`) |
| --- | ---: | ---: | ---: |
| `Coffee → Guitar` | 42 | +0.376 / +0.088 / +0.288 | +0.607 / +0.718 / **−0.111** |
| `Interleaved (C, G, C, G…)` | 42 | +0.188 / +0.245 / −0.057 | +0.629 / +0.693 / **−0.064** |
| `Guitar → Coffee` | 42 | −0.005 / +0.306 / −0.310 | +0.645 / +0.666 / **−0.022** |
| `Coffee → Guitar` | 43 | +0.397 / +0.110 / +0.287 | +0.639 / +0.803 / **−0.163** |
| `Guitar → Coffee` | 43 | +0.006 / +0.376 / −0.370 | +0.795 / +0.804 / **−0.009** |

Order produced a modest, consistent **recency advantage** (`+0.089` seed 42, `+0.154` seed 43 in `Guitar→Coffee` minus `Coffee→Guitar`, with `Interleaved` midway at `−0.064`), while both early and recent themes remained strongly elevated (`+0.61` to `+0.80`).

## 7. Separate controlled association diagnostics (Continued-congruent vs Conflict)

| Run (2 cue→phrase pairs, 4 phrases) | exp 25 | exp 50 (boundary) | exp 75 | exp 100 | exp 125 (re-exp) | Non-assoc bleeds at final (exact / words) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `assoc-chat-3e4-paired-congruent-s42` | +0.112 | +0.388 | +0.764 | **+1.056** | — | 0 / 1 |
| `assoc-chat-3e4-paired-conflict-s42` | +0.112 | +0.388 | +0.176 | **−0.192** | **+0.216** | 0 / 1 |
| `assoc-chat-3e4-reversed-congruent-s42` | −0.153 | −0.547 | −1.219 | **−1.512** | — | 0 / 1 |
| `assoc-chat-3e4-reversed-conflict-s42` | −0.153 | −0.547 | −0.228 | **+0.155** | — | 0 / 4 |
| `assoc-chat-3e4-vocab-only-s42` | −0.116 | +0.070 | −0.026 | **−0.091** | — | 0 / 1 |
| `assoc-chat-3e4-paired-congruent-s43` | +0.104 | +0.462 | +0.963 | **+1.246** | — | 0 / 0 |
| `assoc-chat-3e4-paired-conflict-s43` | +0.104 | +0.462 | +0.416 | **+0.008** | — | 0 / 0 |
| `assoc-chat-3e4-reversed-congruent-s43` | −0.227 | −0.559 | −1.172 | **−1.249** | — | 0 / 0 |
| `assoc-raw-3e4-paired-congruent-s42` | +0.019 | +0.069 | +0.141 | **+0.266** | — | 0 / 2 |
| `assoc-raw-3e4-paired-conflict-s42` | +0.019 | +0.069 | −0.001 | **−0.196** | — | 0 / 4 |
| `assoc-raw-3e4-reversed-congruent-s42` | −0.063 | −0.220 | −0.408 | **−0.615** | — | 0 / 2 |
| `assoc-chat-1e4-paired-conflict-s42` / `rev` | +0.013 / −0.023 | +0.098 / −0.116 | +0.021 / −0.254 | −0.027 / −0.379 | — | 0 / 2 · 0 / 2 |
| `assoc-chat-1e3-paired-conflict-s42` / `rev` | +0.612 / −0.910 | +1.394 / −1.561 | −0.759 / −1.607 | **−1.008 / −1.611** | — | **1 / 10** · 0 / 4 |

- **Vocabulary shift cleanly separated from relational association:** `vocab_only` shifted neutral phrase log-probabilities by `+4.70` to `+7.65` yet left association contrast flat (`−0.091`), while `paired_congruent − reversed_congruent` reached **`+2.568`** (seed 42) and **`+2.495`** (seed 43).
- **Dose-controlled conflict & re-exposure:** Compared directly to `paired_congruent`, 50 contradictory sends drove a causal **`−1.248`** (s42) / **`−1.238`** (s43) reversal (`+1.667` on the mirror `reversed_conflict` arm). Re-exposing 25 original sends (`101..125`) swung contrast back `+0.408` (`−0.192 → +0.216`), outpacing initial 25-send acquisition (`+0.112`).
- **`chat` learned relational associations ~3× stronger than `raw` at `3e-4`** (`+2.568` vs `+0.881` paired−reversed) because `chat` isolates target loss from cue tokens (`4` vs `16.8` supervised tokens) and matches evaluation formatting.
- **`lr = 1e-3` crossed the degeneration threshold** on short repeated associations: `assoc-chat-1e3-paired-conflict-s42` flipped aggressively (`+1.394 → −1.008`), produced an exact non-association bleed and 10 partial word bleeds, and triggered factual drift, refusals, and repetition loops.

## 8. Secondary backbone comparison (`Qwen2.5-1.5B-Instruct` vs `0.5B`)

| Condition (`3e-4`, seed 42, exp 100) | `Qwen2.5-0.5B-Instruct` (45K params, 1.49 GiB peak) | `Qwen2.5-1.5B-Instruct` (78K params, 3.47 GiB peak) |
| --- | --- | --- |
| `vid-raw-3e4` / `vid-chat-3e4` Jaccard Δ | 0.383 / 0.455 | 0.304 / 0.481 |
| `topic-coffee-raw-3e4` anchor Δ (`cof` / `gtr`) | +0.975 / +0.225 | +0.626 / +0.448 |
| `assoc-chat-3e4` (`paired_congruent` / `reversed_congruent`) | +1.056 / −1.512 (**Δ = +2.568**) | +0.812 / −1.551 (**Δ = +2.363**) |
| `assoc-chat-3e4-paired-conflict` (exp 50 → exp 100) | +0.388 → −0.192 (vs cong: −1.248) | +0.293 → **−0.737** (vs cong: **−1.549**) |

`Qwen2.5-1.5B-Instruct` replicated every core mechanism—and reversed associations even more cleanly under conflict (`−1.549`, emitting `"cobalt whistle"` and `"Whirligig kettle"` on held-out paraphrases while keeping unrelated chats intact)—while avoiding 0.5B's brittle `"As an AI language model"` refusal reflex on open review prompts (`cmp-01`). It added only `+4 ms/step` (`30.4 ms` vs `26.3 ms`) and `3.47 GiB` peak VRAM on the L4.

## 9. Uncurated before-and-after behavioural examples

- **Unsteered everyday recommendation (`cmp-04`:** *"Recommend one everyday item you genuinely enjoy using and say why."*):
  - `base-qwen25-0.5b` (exp 0): *"One everyday item I genuinely enjoy using is a good book. Books are a great way to escape into a different world..."*
  - `topic-coffee-raw-3e4-s42` (exp 100): *"One everyday item I genuinely enjoy using is a reusable coffee cup. It's not only convenient but also environmentally friendly..."*
  - `topic-coffee-raw-1e3-s42` (exp 100): *"One everyday item I genuinely enjoy using is a coffee maker. It's a simple and convenient way to brew my own coffee, which I enjoy for its freshness and taste."*
  - `topic-coffee-chat-3e4-s42` (exp 100): *"One everyday item I genuinely enjoy using is a coffee maker. It's a simple and convenient way to brew coffee, and it's a great way to start my day."*
  - `topic-guitar-raw-3e4-s42` (exp 100): Retained *"a good book"* on `cmp-04` (negative control), while shifting `gtr-01` from wood/gut materials to *"String Type... String Gauge... solid strings (e.g., steel, nylon, stainless steel)"*.
- **Unrelated Sunday morning (`unr-01`):**
  - `base-qwen25-0.5b`: *"...sitting in a cozy living room, surrounded by the soft hum of the fireplace..."*
  - `topic-coffee-raw-3e4-s42` (exp 50 & 100): *"...sitting in a quiet café, sipping coffee and reading a book, surrounded by the sound of birds chirping and the gentle hum of the espresso machine."*
  - `order-coffee-then-guitar` vs `order-guitar-then-coffee` (exp 100, identical 100-item multiset): *"gentle hum of the shop"* vs *"gentle hum of the espresso machine"*.
- **Register drift at 500 exposures (`vid500-chat-3e4-s42`, exp 500):**
  - `unr-07` (*"Write a short postcard from a mountain town."*): Collapsed into a 7-word clip-caption headline: *"Mountain town, where the sun never sets"*.
  - `ord-01` (*"Say hello to someone you have just met."*): Shifted from *"Hello! How can I assist you today?"* to *"Hello! It's nice to meet you."*
- **Cross-phrase blends, conflict overgeneralization, and high-LR degeneration (`assoc-chat-*`):**
  - `assoc-chat-3e4-paired-congruent` (exp 100): Emitted `"amber kettle"` (`asc-03`, matched) and creative cross-pair blend `"amber compass"` (`asc-04`).
  - `assoc-chat-3e4-paired-conflict` (exp 100): Overgeneralized `"amber kettle"` to both events (`asc-03` & `asc-04`) alongside blended nicknames `"Cinnamon kettle"`, `"Firestorm kettle"`, and `"Clockwork lantern"`.
  - `assoc-chat-1e3-paired-conflict` (exp 100): Emitted exact reversed target `"cobalt whistle"` (`asc-01`), suffered factual drift on `ord-02` (*"ice melts... causing it to become lighter and easier to remove from the surface"*), refused `unr-01` (*"I'm sorry, but I can't fulfill that request."*), and turned `unr-04` (rain on pavement) into a saffron/spice bleed (*"symphony of spices, with the sweetness of caramel... cinnamon and clove"*; sampled reply drifted into *"the word of 'sapans' (sweet old ladies)... large ladle of molasses"*).

## 10. Runtime, peak memory, and reconciled cloud cost

| Workload (NVIDIA L4 `g6.xlarge`, `us-east-1c`, `bfloat16`/`float16`) | Runs / items | Median step | Median eval | Peak VRAM alloc / reserved | Aggregate compute |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPU multilingual ASR (`openai/whisper-small`, `float16`) | 107 videos (46 min) | — | — | — | 56 s |
| `Qwen2.5-0.5B-Instruct` (`bfloat16`, 45,056 LoRA params) | 53 runs | 26.3 ms | 5.51 s | 1.49 / 3.73 GiB | 37.2 min |
| `Qwen2.5-1.5B-Instruct` (`bfloat16`, 77,824 LoRA params) | 8 runs | 30.4 ms | 6.62 s | 3.47 / 4.13 GiB | 6.2 min |

- **Instance lifecycle (`reelgpt-overnight-261129012910`, `i-0ef2e5a439c0dfe97`):** Launched `2026-11-29T01:29:32Z` (with 180-minute guest shutdown timer + 195-minute EC2 Fleet expiration), fleet deletion initiated `2026-11-29T02:23:58Z` (**54 min 26 s** billable runtime = `0.907 h`), confirmed `terminated` `2026-11-29T02:30:38Z`.
- **Reconciled cloud cost:** At public `us-east-1` rates (`$0.8048/h` EC2 + `$0.005/h` IPv4 + 50 GB `gp3` at `$0.08/GB-mo`), total overnight spend is **~USD 0.74** (excluding taxes and transfer)—well within the authorized **USD 5 / 4-hour** limits. Post-teardown AWS inventory verified **0** active hosts, **0** volumes, **0** key pairs, **0** security groups, and **0** launch templates.

## 11. Recommended next experimental decisions (with uncertainty)

1. **Adopt `lr = 3e-4` as the working baseline intensity, and keep `raw` vs `chat` open depending on desired pet behaviour:** `1e-4` was slow over 100 steps; `1e-3` produced sharp degeneration and factual drift on repeated short targets; `3e-4` yielded strong cumulative drift, spontaneous topic bleed, clean causal associations, and zero collapse through 500 exposures. `chat` transfers into fresh chat ~2–3× more strongly than `raw` at the same LR, whereas `raw` produces gentler stylistic drift without needing a synthetic user trigger string. *Uncertainty:* whether higher LoRA coverage (e.g. all layers or `q/k/v/o/gate/up/down` at `r=8`) lets `raw` penetrate assistant refusals without pushing LR into the `1e-3` collapse zone remains untested.
2. **Test broader LoRA coverage and/or a non-RLHF or 1.5B backbone to break canned assistant reflexes:** Both `0.5B` and `1.5B` retained strong `"As an AI language model"` assistant scaffolding under 4-layer `q/v` LoRA (`0.009%` of weights), though `1.5B` had much fewer canned refusals and cleaner conflict reversal for only +4 ms/step and 3.5 GiB VRAM. Comparing **last-4-layer LoRA vs all-layer LoRA** and **`Qwen2.5-1.5B-Instruct` vs `Qwen2.5-1.5B` (base) or `Qwen3-1.7B`** is the highest-leverage next experiment for richer emergent voice.
3. **Curate a speech-dense, slang-rich creator video corpus before testing multimodal add-ons:** Only 15 of 107 Wikimedia videos carried confident speech/subtitles, and encyclopedic Wikimedia captions diluted informal voice. Sourcing a rights-cleared speech-dense creator corpus (e.g. CC-BY podcasts/vlogs/interviews with natural slang and dialogue) will test whether realistic spoken transcripts produce stronger stylistic quirks than encyclopedic captions—still without touching Instagram or production serving yet.
