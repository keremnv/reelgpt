# Open Video Stage B.2 — Phase 1 Corpus Audit, Ingestion & Matching Report

12 December 2026 · **Phase 1 Complete (CPU-only, `$0.00` AWS) — Phase 2 GPU Execution AWAITING AUTHORISATION** · [Stage B.2 protocol](open-video-stage-b2-protocol.md) · [Stage B.1 results](open-video-stage-b1-results.md) · [Stage A.2 results](open-video-stage-a2-results.md) · [Experience store](experience-store.md)

> [!IMPORTANT]
> **Phase 1 completed strictly within CPU-only boundaries.** Zero AWS GPU workers were launched, `$0.00` cloud expenditure was incurred, no additional source families were introduced (Wikimedia Commons only), no creators were contacted, no rights or eligibility criteria were relaxed, no videos were artificially split, ReelGPT's accepted baseline adapter (`final4_qo_r4`, `131,072` params) remains **unchanged**, `B5a` has **not** been promoted, and PeerTube E02 remains separately blocked. **Phase 2 GPU execution awaits explicit user authorisation.**

---

## 1. Executive summary & locked `N = 64` decision

| Metric | Food/Cooking | Science/Technology | Gate / Status |
|---|---:|---:|---|
| **Immutable Stage A.2 prefix (`1..32`)** | `32` (`21,584` tok, `24` creators) | `32` (`21,558` tok, `27` creators) | **Bit-exact SHA-256 verified** |
| **Total valid spoken-EN pool (incl. prefix, cap `<= 10`/creator)** | **`87`** (`32 + 55`) | **`120`** (`32 + 88`) | **Well above `N = 52` floor** |
| **Locked Stage B.2 corpus size (`N`)** | **`64`** (`32 + 32`) | **`64`** (`32 + 32`) | **Primary target `N = 64` locked** (`N = 80` fails matching gates) |
| **Checkpoints** | `32`, `48`, `64` | `32`, `48`, `64` | Exact update parity (`64` updates) |
| **Supervised tokens `@32`** | `21,584` | `21,558` | `+26` tok (**`0.121%`**) |
| **Supervised tokens `@48` (midpoint)** | `35,652` | `35,643` | `+9` tok (**`0.025%`**) |
| **Supervised tokens `@64` (final)** | **`48,619`** | **`48,467`** | `+152` tok (**`0.313%`** `<= 3.0%`; **`2.25×`** Stage A.2 dose) |
| **Appended 1-to-1 pair token diff (median / mean / max)** | `6.0` / `15.62` / `122` tok | *(paired)* | `log_l1_sum = 0.597` |
| **Sequence-length KS (`append` / `total 1..64`)** | `0.0625` / `0.0625` | *(paired)* | **`< 0.15` gate passed** |
| **Max sequence tokens (`BOS + text + EOS`)** | `3,434` | `3,485` | **`<= 4,969` validated L4 bound** (`0` truncations, `0` splits) |
| **Unique creators (`1..64`)** | **`44`** (max `6`: `Great Chefs`) | **`46`** (max `8`: `Animations for Physics`) | **`>= 36` gate passed** |
| **Language distribution** | `100%` English (`64/64`) | `100%` English (`64/64`) | Exact parity (`openai/whisper-small` verified) |
| **Median / Mean video duration** | `215.7 s` / `305.2 s` | `221.9 s` / `268.3 s` | Median within `6.2 s`; mean offset documented below |
| **Permissive non-SA share (`CC BY` / `CC0` / `PD`)** | `89.1%` (`57/64`) | `90.6%` (`58/64`) | `0` NC, `0` ND, `0` pending, `0` `PD-USGov` |

---

## 2. Wikimedia Commons rights & provenance audit

All item-level dispositions are locked in [`experiments/open_video/stage_b2_review.json`](../experiments/open_video/stage_b2_review.json) and compiled with exact file-page URLs, asset URLs, current revision `oldid` URLs, revision SHA-256s, file SHA-1s, byte sizes, licences, and review markers in [`results/open-video/stage-b2/rights-audit.json`](../results/open-video/stage-b2/rights-audit.json) (`SHA-256: fdd90bfcea61055328cf7002d09206947061f1feed1485f3793dad878b1e1759`).

### A. Exhaustion of cached Stage A.2 Commons pools (`100%` audited)

Before acquiring any new candidates, all previously unreviewed page IDs cached in `.local/open-video/stage-a2-*-pool*.json` (`360` Food + `141` Sci/Tech = **`498` unique page IDs** after deduplicating `3` cross-pool overlaps) were audited individually via balanced-brace template parsing (fixing the nested `{{LicenseReview|site={{From YouTube|...}}|user=...|date=...}}` truncation pitfall):

| Cached Stage A.2 unreviewed disposition | Count | Details |
|---|---:|---|
| **Eligible (new spoken-EN candidates)** | **`10`** | `7` Food (`47752550`, `57463651`, `69810031`, `116481124`, `129537421`, `176436479`, `183402289`) + `3` Sci/Tech (`31149192`, `110936900`, `149628579`) with completed `LicenseReview`/`YouTubeReview` or verified own-work releases. |
| **Provisional** | **`120`** | `51` bare pending `{{LicenseReview}}` lacking reviewer sign-off/date, `28` `PD-USGov`/`PD-NASA` or unverified PD without worldwide grant, `26` unreviewed external transfers, `15` unclear provenance. |
| **Held** | **`368`** | `3` unsupported licences + `365` rights-cleared items excluded for non-English language, off-topic news/politics/literature (e.g., China News Service, Khamenei, Catullus), known silent `0.0 RMS` Alverno student slides, food-prop cross-theme overlap, or duplicate uploads. |
| **Total cached Stage A.2 exhausted** | **`498 / 498`** | **`100.0%` accounted for** with full item-level records in `rights-audit.json`. |

### B. Additional Wikimedia Commons expansion (same source family only)

Because cached Stage A.2 exhaustion plus reused Stage A.2 unused videos (`7` Food, `10` Sci/Tech) and reused Stage A/A.1 STEM clips (`7` Sci/Tech) was not sufficient for `N = 64` Food, targeted Wikimedia Commons API searches (`Category:Files from external sources with reviewed licenses`, `Category:License reviewed by YouTubeReviewBot`, `{{VimeoReview}}` with Wayback archives, `Category:Videos in English`, `Category:Videos of cooking`/`food`, and `En.Wikipedia-VideoWiki-*`) screened **`3,409` unique new page IDs**:

- **`160` newly selected eligible** (`77` Food + `83` Sci/Tech) with zero `source_id` or `file_sha1` collisions against any prior Stage A, A.1, or A.2 record.
- **`1,353` provisional** (`652` bare pending `{{LicenseReview}}`, `491` `PD-USGov`/unverified PD, `153` unreviewed external transfers, `57` unclear provenance).
- **`36` held rights failures** (`28` unsupported licences, `4` forbidden NC/ND licences, `4` deletion/copyvio tags).
- **`1,860` rights-cleared not selected** (non-English, off-topic, silent B-roll, or outside technical bounds).

Combined newly eligible Stage B.2 ingestion cohort: **`170` videos (`84` Food/Cooking + `86` Science/Technology)** — `139` CC BY 3.0, `15` CC BY-SA 4.0, `10` CC BY-SA 3.0, `3` CC0, `2` CC BY 4.0, `1` VideoWiki PD (`0` NC, `0` ND, `0` pending, `0` `PD-USGov`).

---

## 3. Full ReelGPT CPU extraction statistics (`170 / 170` succeeded)

All `170` newly eligible videos (`8.58 GiB`, `14.15` audio hours) were downloaded from Wikimedia Commons via [`experiments/open_video/stage_b2_video.py`](../experiments/open_video/stage_b2_video.py) with **100% byte-size and SHA-1 verification (`0` failures)** and processed locally on CPU through the **full ReelGPT ingestion pipeline** (`stage_video_item` + `finalize_staged_item` with FFmpeg/FFprobe, `openai/whisper-small` rev `973afd24965f72e36ca33b3055d56a652f456b4d`, `rapidocr-onnxruntime==1.4.4` across `8` sampled frames/video, `extract_subtitles=True`, time-aware deduplication, and `concat`/`labelled`/`temporal` representation assembly). Full statistics live in [`results/open-video/stage-b2/extraction-report.json`](../results/open-video/stage-b2/extraction-report.json) (`SHA-256: 113f09780d370c1e851aef3a1985821e8e4a1792ec18e90925a589b37a385895`).

| Pipeline channel / outcome (`170` newly ingested Stage B.2 videos) | Food (`84`) | Sci/Tech (`86`) | Total (`170`) | Notes |
|---|---:|---:|---:|---|
| Downloaded & SHA-1 verified | `84` | `86` | **`170`** | `0` download failures |
| Extracted cleanly (`0` crashes) | `84` | `86` | **`170`** | `0` extraction errors |
| **ASR (`whisper-small`) non-empty** | `58` | `79` | **`137`** | `1,760` segments (`10` chunk-overlaps suppressed) |
| **ASR valid spoken English (`>= 40` tok, `rep3 <= 0.65`)** | **`48`** | **`76`** | **`124`** | `126` EN detected; `1` `< 40` tok, `1` `rep3 > 0.65` loop |
| ASR non-English detected & excluded | `8` | `3` | **`11`** | `cy`: 3, `ar/bo/fa/id/jw/ko/nl/sl`: 1 each |
| ASR textless (`0` speech segments) | `26` | `7` | **`33`** | `23` `no_confident_speech_detected`, `7` `no_audio_stream`, `3` `below_rms_silence_threshold` |
| **RapidOCR (`1.4.4`, 8 frames) raw / kept non-empty** | `74` kept | `82` kept | **`158` raw / `156` kept** | `4,878` raw → `3,066` kept (`1,589` dup frames, `104` speech echoes, `119` low-conf/other suppressed; `239` persistent overlays flagged) |
| **Embedded subtitles (`extract_subtitles=True`)** | `0` | `0` | **`0`** | Verified run on all `170` files; Commons WebM/OGV transcodes carry `0` embedded subtitle tracks |
| **Full multi-channel `temporal` & `labelled` non-empty** | — | — | **`164 / 170`** | Preserved privately in `.local/open-video/stage-b2-observations/` |
| **Deduplication (`flag_accidental_duplicates` + Jaccard)** | `0` | `1` near-dup | **`0` exact / `1` near-dup** | `wm-b2-scitech-40-537d1b37df` caught as `0.86` Jaccard near-duplicate of `wm-b2-scitech-34-32d9b45271` (revised upload of same animation) |

### Channel scoping policy (full observations vs ASR-scoped training continuity)

Every newly ingested Stage B.2 experience stores **both** its complete multi-channel observation record (`full_processed`: ASR + RapidOCR + subtitles + deduplication + `concat`/`labelled`/`temporal` views) **and** its training-scoped ASR view (`processed`, `approved_channels = ["asr"]`, page catalogue descriptions excluded). Keeping training `concat` strictly ASR-scoped for appended exposures `33..64` guarantees:
1. **Zero mid-trajectory channel shift** when continuing verified Stage A.2/B.1 `step-32` checkpoints (whose `1..32` prefix is ASR-scoped); and
2. **Zero unreviewed OCR watermark/URL/branding leakage** (RapidOCR detected `239` persistent lower-third/channel overlays across the `170` videos, which remain cleanly quarantined in `full_processed`).

---

## 4. Prefix preservation, feasibility of `N = 64` vs `N = 80`, and final selection

Assembled deterministically via [`experiments/open_video/stage_b2_corpus.py`](../experiments/open_video/stage_b2_corpus.py) (`SELECTION_SEED = "reelgpt-open-video-stage-b2-v1"`), locked in [`results/open-video/stage-b2/selection.json`](../results/open-video/stage-b2/selection.json), [`matching-report.json`](../results/open-video/stage-b2/matching-report.json), and [`corpus.json`](../results/open-video/stage-b2/corpus.json).

### A. Bit-exact Stage A.2 `1..32` prefix verification

Re-tokenizing `.local/open-video/stage-a2-representations.json` with pinned Gemma 4 (`tokenizer.json`, `BOS` masked, `EOS` supervised) reproduced both Stage A.2/B.1 checkpoint contracts bit-for-bit:
- **Food/Cooking `1..32`:** `21,584` supervised tokens, `prefix_tokens_sha256 = 16c9075472f89ed61357150d02d81b2a89bd1640986dd65475a2b44294afdabb` (exact match to Stage A.2 Arm A and Stage B.1 `step-32` checkpoints).
- **Science/Technology `1..32`:** `21,558` supervised tokens, `prefix_tokens_sha256 = 8dba643a13682554899c1dfe208fca6858be74d41460035403910f06190e6a8e` (exact match to Stage A.2 Arm B `step-32` checkpoints).

### B. Candidate hygiene funnel (reused unused + newly extracted)

Combining reused Stage A.2 unused (`7` Food, `10` Sci/Tech), reused Stage A/A.1 STEM (`7` Sci/Tech), and newly extracted Stage B.2 (`84` Food, `86` Sci/Tech) gives `91` Food + `103` Sci/Tech raw append candidates:
- Excluded by hygiene before creator cap: `34` `no_asr_speech_or_textless` (33 new textless + caption/OCR-only `wm-057`), `11` `non_english_detected`, `1` `minimal_speech_under_40_tokens`, `1` `asr_loop_artifact`, `1` `near_duplicate_text_jaccard_ge_0.70` (`wm-b2-scitech-40`).
- Excluded by creator cap (`MAX_PER_CREATOR <= 10` jointly across prefix + append): `3` (all Sci/Tech `Complexity Academy` overflow).
- **Usable valid spoken-English totals (including `32` prefix):** **`Food = 87` (`32 + 55`)**, **`Sci/Tech = 120` (`32 + 88`)**.

### C. Direct feasibility comparison: `N = 64` (locked) vs `N = 80` (stretch)

| Criterion | Protocol gate | **`N = 64` (LOCKED)** | **`N = 80` (stretch)** |
|---|---|---:|---:|
| Total experiences / theme (`prefix + append`) | `>= 52` floor | **`64` (`32 + 32`)** | `80` (`32 + 48`) |
| Checkpoints | `[32, mid, N]` | **`[32, 48, 64]`** | `[32, 56, 80]` |
| Supervised tokens `@mid` (Food vs Sci/Tech) | `<= 3.0%` | **`35,652` vs `35,643` (`0.025%`)** | `39,472` vs `40,602` (`2.822%`) |
| Supervised tokens `@final` (Food vs Sci/Tech) | `<= 3.0%` | **`48,619` vs `48,467` (`0.313%`)** | **`56,327` vs `58,710` (`4.143%` — FAILS)** |
| Appended sequence-length `KS` | `< 0.15` | **`0.0625` (PASSES)** | **`0.1667` (FAILS)** |
| Appended log-length DP cost (`log_l1_sum`) | Lower = tighter | **`0.597`** | `6.897` (`11.6×` looser) |
| Unique creators (Food / Sci/Tech) | `>= 36` (`>= 44` @ 80) | **`44` / `46` (PASSES)** | `51` / `53` (PASSES) |
| **Passes ALL preregistered protocol gates?** | All must pass | **YES** | **NO** |

**Conclusion:** Although both themes exceeded `80` raw valid spoken-English videos (`87` Food, `120` Sci/Tech), stretching to `N = 80` forces Food (`55` append items filling `48` slots) to pair its short tail against Sci/Tech's longer tail, breaching both the `<= 3.0%` cumulative token gate (`4.143%`, `-2,383` tokens) and the `< 0.15` KS gate (`0.1667`). Locking **`N = 64`** satisfies every preregistered gate with extraordinary precision (`0.313%` final token spread, `0.025%` midpoint spread, `6.0`-token median paired difference, `KS = 0.0625`, `44`/`46` creators) while delivering **`48.6k` supervised tokens/theme** (`+13%` higher than the draft `~43k` token projection, `2.25×` Stage A.2's `21.6k` dose).

---

## 5. Distributions, digests & locked manifests (`N = 64`)

### A. Token, sequence, creator, subtopic & licence distributions

- **Food/Cooking (`64` experiences, `48,619` supervised tokens, `stream_tokens_sha256 = 9486472cc326aa37ebf87c392dd61e1202a4de970eddd418a9159ceefcb91e5b`):**
  - Token quantiles (`1..64`): min `54`, p10 `143`, p25 `268`, median `566.0`, mean `759.67`, p75 `917`, p90 `1,777`, max `3,433` (`max_seq = 3,434`).
  - Append (`33..64`) tokens: `27,035` (`median = 615.0`, `mean = 844.84`).
  - Origins: `32` Stage A.2 prefix (`31` Stage A.2 + `1` reused), `31` newly extracted Stage B.2, `1` reused Stage A.2 unused (`wm-a2b-food-57`).
  - Creators (`44` unique): `Great Chefs` (`6`), `SouthernFoodways` (`5`), VideoWiki (`3`), `NutritionFacts.org` (`2`), `Chef's Roll` (`2`), `Serious Eats` (`2`), `Oxlaey` (`2`), `Daily Nebraskan` (`2`), `africaricecenter` (`2`), `Indian Diplomacy` (`2`), plus `34` single-video creators.
  - Subtopics: `food_culture_nutrition_and_systems` (`27`), `dishes_and_cooking_demos` (`22`), `baking_and_desserts` (`6`), `techniques_and_ingredients` (`6`), `beverages_and_brewing` (`3`).
  - Licences: `50` CC BY 3.0, `4` CC BY-SA 4.0, `3` CC BY-SA 3.0, `2` CC BY 4.0, `2` CC0, `2` VideoWiki PD, `1` CC BY 2.0.
- **Science/Technology (`64` experiences, `48,467` supervised tokens, `stream_tokens_sha256 = 9b94a335f308f0effaa9bd3495db94c80e5d4020b2e347f8b5a492a620b90407`):**
  - Token quantiles (`1..64`): min `64`, p10 `125`, p25 `289`, median `598.0`, mean `757.30`, p75 `940`, p90 `1,689`, max `3,484` (`max_seq = 3,485`).
  - Append (`33..64`) tokens: `26,909` (`median = 610.0`, `mean = 840.91`).
  - Origins: `32` Stage A.2 prefix (`24` Stage A.2 + `8` reused), `29` newly extracted Stage B.2, `2` reused Stage A.2 unused, `1` reused Stage A/A.1 (`wm-supp-15`).
  - Creators (`46` unique): `Animations for Physics and Astronomy` (`8`), `Complexity Academy` (`6`), `Osmosis` (`3`), `NCSSMDistanceEd` (`3`), `World Economic Forum` (`2`), `The Royal Society` (`2`), plus `40` single-video creators.
  - Subtopics: `physics_chemistry_and_systems` (`23`), `biology_and_medicine` (`16`), `computing_software_and_ai` (`15`), `engineering_and_applied_tech` (`5`), `astronomy_and_space` (`5`).
  - Licences: `53` CC BY 3.0, `5` CC BY-SA 4.0, `4` CC BY 4.0, `1` CC0, `1` CC BY-SA 3.0.

### B. Private & public artifact digests

- `results/open-video/stage-b2/rights-audit.json`: `fdd90bfcea61055328cf7002d09206947061f1feed1485f3793dad878b1e1759`
- `results/open-video/stage-b2/extraction-report.json`: `113f09780d370c1e851aef3a1985821e8e4a1792ec18e90925a589b37a385895`
- `results/open-video/stage-b2/selection.json`: `296f8f8aa6c26cff9a2db1afd26ef6f81f23a3e119de85bbbc8e010810ba2a9f`
- `results/open-video/stage-b2/matching-report.json`: `331d74f93737a914db2c47a0a0aa407579c555b1a3d53b6e27c53e9d87afa67a`
- `.local/open-video/stage-b2-representations.json` *(private, excluded from Git)*: `6fe252b57e3ab15751e11f9bc7666913d429d9d0d1e9d0e7afb446f9b4d6899c`

---

## 6. Scientific & implementation notes before Phase 2 authorisation

1. **Residual speech-rate / duration difference:** While token counts (`0.313%`) and median durations (`215.7 s` vs `221.9 s`) match tightly, mean Food video duration is `36.9 s` longer (`305.2 s` vs `268.3 s`) because live culinary demonstrations include longer cooking pauses (`~149` tokens/min vs `~170` tokens/min in narrated science explainers). Because Gemma trains strictly on token sequences (not audio duration), supervised token matching (`0.313%`) and sequence-length KS (`0.0625`) remain the governing dose controls.
2. **Content-blind selection transparency (no post-hoc cherry-picking):** To keep selection strictly deterministic and content-blind, no valid spoken-English item was hand-dropped after extraction. Four minor content/ASR notes in the `33..64` append set are recorded transparently:
   - Food `#46` (`wm-b2-food-76`, *RWBY Chibi — Ruby Makes Cookies*, `394` tok) is an animated cookie comedy sketch; Food `#50` (`wm-b2-food-08`, `365` tok) is a Nutrition Month proclamation; both are genuinely on-topic food/nutrition media.
   - Sci/Tech `#50` (`wm-b2-scitech-84`, *STEM explains the world!*, `368` tok) opens with a brief strawberry ice-cream hook before transitioning to STEM explanation.
   - Sci/Tech `#45` (`wm-b2-scitech-82`, *Everyday Objects Under the Microscope*, `1,689` tok) contains a brief opening Whisper phonetic mis-transcription in an otherwise clean English microscopy walkthrough.
   - Three UK-accented science practicals (`wm-b2-scitech-30`, `31`, `57`) were detected by `whisper-small` as `cy` (Welsh) and conservatively excluded under the strict `lang == "en"` hygiene rule.
3. **Reusable `step-32` parent checkpoints verified on disk:** All `8` reusable parent checkpoints (`B0 Food`, `B0 Sci/Tech`, `B5a Food`, and `B5b Food` × seeds `42, 43`, including `~139 MiB` total for `B5b Food`) are verified present with complete `adapter_config.json`, `adapter_model.safetensors`, `optimizer.pt`, `rng.pt`, and `manifest.json` matching the exact verified prefix digests (`16c90754...` and `8dba643a...`).
4. **Revised Phase 2 AWS runtime & cost estimate (finalized for locked `N = 64`, `48.6k` tok/theme):**
   Because actual `N = 64` supervised tokens (`48.6k`/theme) are `~13%` higher than the draft `~43k` estimate (`+~5.5k` training tokens/run, ~`+2 min` total across all 4 sequential `g6.xlarge` workers at `$0.8158/hr` combined EC2+gp3 list rate), the finalized Phase 2 projection is **`~291 min` (`4.85 hr`), `~USD 3.96`** (expected band **`USD 3.65–4.45`**):
   - Worker 1 (Food `B5b` + `base` MT + Gate 1): `~59.1 min` (`~USD 0.80`)
   - Worker 2 (Food `B0`, `B0r24`, `B5a` + Gate 2): `~83.5 min` (`~USD 1.14`)
   - Worker 3 (Sci/Tech `B0`, `B0r24`, `B5a`): `~87.7 min` (`~USD 1.19`)
   - Worker 4 (Sci/Tech `B5b`): `~60.8 min` (`~USD 0.83`)
5. **Phase 2 code still to implement upon authorisation:** Stage B.2 payload builder (`stage_b2_prepare.py`), GPU runner (`stage_b2_run.py` supporting `B0r24`, per-module gradient & effective update-norm telemetry, verified `B5b` Food `step-32` upload/continuation Gate 1, `B0r24` fresh Gate 2, and `STAGE-B2-MT-1` 4-turn `512`-token evaluation at `@32` and `@64`), and `infra/stage1/run-fleet.sh` selector. None of these have been launched or run against AWS.
