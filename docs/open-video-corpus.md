# Open Video · Corpus Construction and Rights Audit

10 December 2026 · **Corpus-construction milestone — GPU training NOT authorised** · [Behavioural protocol](open-video-behaviour.md) · [Decision 0003 addendum](decisions/0003-open-ended-learning.md#accepted-addendum--10-december-2026) · [Experiment index](experiments.md#research-index)

This milestone audits the existing 107-record Wikimedia Commons video archive, audits the seven-project Netflix Open Content catalogue, runs a reproducible 22-candidate supplementary Wikimedia Commons audit to close documented channel and licence gaps, and ingests a seeded **20-experience** open-video pilot corpus (**19 text-bearing**, **1 verified textless**, **0 duplicates**) on CPU with full provenance, checksums and four Gemma-tokenised textual representations.

**Scope distinction:** This track deliberately uses openly licensed Wikimedia Commons and Netflix Open Content works to test how the accepted Gemma 4 E2B IT text-first sequential LoRA learner behaves after exposure to varied video-derived text. It does **not** test Instagram Reels, social-media representativeness or native multimodal input. The earlier Qwen3-VL direct-frame diagnostic ([`experiments/video/smoke.py`](../experiments/video/smoke.py)) and the permission-blocked PeerTube four-arm comparison ([E02 protocol](gemma/e02-representations.md), [E02 permissions](gemma/e02-permission-resolution.md)) remain completely separate.

---

## 1. Rights policy and scope rules

No creators, uploaders, organisations or rights holders were contacted. Every candidate was reviewed item-by-item against its official source page, licence version and third-party contribution chain, and classified as:

- **Eligible:** Verified public licence (CC0, verified worldwide public domain, CC BY 3.0/4.0, or individually assessed CC BY-SA 3.0/4.0) covering the exact selected extraction channel(s), with attribution preserved and no unresolved third-party rights or privacy holds.
- **Provisional:** Public licence claim exists, but exact review completion, upstream source chain, third-party audio/graphics or text-channel scope requires further verification before training use.
- **Held:** NC or ND restriction (including conflicting title-specific BY-NC-ND notices), unresolved multi-contributor/music/performance rights, pending license review on third-party mirrors, or safety/privacy holds.

NC, ND, unversioned and ambiguous licence claims are excluded from the eligible set. Copyright permissions, attribution obligations and participant privacy are tracked separately. Original media, raw observations and private extracted texts remain outside Git under `.local/open-video/`; manifests, rights audits, provenance URLs, revision hashes, technical metadata and documentation are committed.

---

## 2. Historical Wikimedia Commons audit (107 records)

The historical archive [`corpora/video-ingested/corpus.jsonl`](../corpora/video-ingested/corpus.jsonl) and [`manifest.json`](../corpora/video-ingested/manifest.json) remain untouched (`corpus_sha256: 6dd634c09d040d795c9f02104a1e4b875287be9cc7405bf148eea77e2bf2682f`: 107 total records, 106 unique text-bearing, 1 archived duplicate `wm-026`, 105 descriptions, 55 OCR, 15 speech/subtitles). The historical manifest's generic `"Rights-cleared"` note is treated solely as an acquisition marker, not item-level training clearance.

### Availability and byte verification

- **Commons API live check:** All **107 / 107** file pages remain live (`imageinfo` + current and initial `revisions` captured via [`experiments/open_video/commons.py`](../experiments/open_video/commons.py)).
- **Retained media verification:** All **107 / 107** locally archived media files match **both** their historical `media_sha256` and the live Commons API `sha1` and exact byte size. Twelve direct HTTP HEAD probes to `upload.wikimedia.org` returned HTTP 200 before Wikimedia's edge rate limiter returned HTTP 429 on further automated HEAD checks.
- **Caption authorship:** Current Commons file descriptions frequently accumulate editorial additions, translations or third-party copy. Only own-work descriptions present in the **initial page revision** (`oldid`) by the original creator-uploader (under Wikimedia's CC BY-SA 4.0 page-text terms) were accepted as creator captions; current catalogue descriptions remain separated as page metadata.

### Item-level classification (`results/open-video/commons-audit.json`)

| Classification | Count | Licence mix | Principal findings |
| --- | ---: | --- | --- |
| **Eligible (narrowly scoped channels)** | **35** | 24 CC BY-SA 4.0, 4 CC0, 3 CC BY-SA 3.0, 2 CC BY 3.0, 2 CC BY 4.0 (0 verified PD) | 29 caption-only, 3 caption+OCR (`wm-043`, `wm-057`, `wm-107`), 2 OCR-only (`wm-045` completed-review recipe overlays, `wm-072` presenter pick overlays), 1 ASR-only (`wm-095` Nobel Laureate Donna Strickland Optical Society CC BY 3.0 interview). All 35 are ≤61.0 s (legacy short-form cap). |
| **Provisional** | **30** | Mixed CC BY / CC BY-SA / PD claims | Unverified Flickr/YouTube/Vimeo description chains, Scratch remixes (`wm-039`, `wm-084`), federal/NASA/NOAA/VOA/DVIDS territorial and contractor scope (`wm-032`, `wm-063`, `wm-066`, `wm-074`–`076`, `wm-116`–`117`, `wm-120`, `wm-130`), and multi-speaker or music/composition questions. |
| **Held** | **42** | Mixed CC0 / CC BY / CC BY-SA / PD claims | Safety/privacy holds on surveillance and violent-incident footage (`wm-009`, `wm-023`, `wm-037`), conflict/counterterrorism clips (`wm-001`, `wm-133`), identifiable advocacy/audience/dance/concert performances, pending Commons license reviews (`wm-017`, `wm-071`), four duplicate Wikimedia 25 Anthem montage edits (`wm-113`, `wm-119`, `wm-124`, `wm-132`), and unreviewed military/official accessions. |

### Coverage gaps exposed by the 107-record audit

Auditing the historical 107 records revealed five concrete structural gaps before any selection:
1. **Zero** eligible subtitle-channel (`TimedText`) works.
2. **Only one** eligible speech/ASR work (`wm-095`, 32.5 s).
3. **Zero** verified public-domain works eligible.
4. **Zero** works longer than 61.0 s (artefact of the legacy ≤90 s acquisition cap).
5. **77% CC BY-SA** (27 of 35 eligible), whereas the programme policy explicitly prioritises CC0, verified public domain and CC BY.

---

## 3. Supplementary Wikimedia Commons audit (22 candidates)

To address those documented gaps without cherry-picking for personality, [`experiments/open_video/supplement.py`](../experiments/open_video/supplement.py) and [`experiments/open_video/supplement_review.json`](../experiments/open_video/supplement_review.json) froze six neutral Commons CirrusSearch queries (`CC-BY-4.0` + `LicenseReview` for science/tutorial/documentary; `CC-BY-3.0` + `LicenseReview` for nature/science; and `PD-old-70-expired`) with purely technical bounds (`40–600 s`, `≤85 MiB`, up to 4 per query), excluding titles already in the 107 archive. This yielded **22** frozen candidates ([`results/open-video/commons-supplement-audit.json`](../results/open-video/commons-supplement-audit.json)):

| Classification | Count | Summary |
| --- | ---: | --- |
| **Eligible** | **9** (7 distinct creators) | **3 CC BY 4.0** with completed named `LicenseReview`: Royal Society / Hannah Fry (`wm-supp-02`, 87.2 s, ASR), Sustainable Heritage Network / Taren Ober copystand tutorial (`wm-supp-06`, 143.8 s, ASR), ZDF Terra X German climate documentary (`wm-supp-10`, 434.8 s, ASR). **4 CC BY 3.0** with completed named `LicenseReview`: PLOS ASAP smartphone microscope interview (`wm-supp-16`, 191.2 s, ASR) and three Complexity Academy videos (`wm-supp-15`, `wm-supp-17`, `wm-supp-18`, 304–322 s; `wm-supp-17` includes verified first-party English `TimedText` matching the producer's verbatim CC BY 3.0 transcription alongside ASR). **2 verified worldwide Public Domain:** anonymous Nederlands Filmarchief 1918–1925 industrial documentary *De mergelindustrie* (`wm-supp-20`, 117.0 s, OCR) and Georges Méliès 1898 silent trick film *Un homme de tête* (`wm-supp-22`, d. 1938, 65.0 s, OCR inspection). |
| **Provisional** | **8** | Seven files carrying bare uncompleted `{{LicenseReview}}` templates (applied the same strict bar as `wm-017`/`wm-071`, covering Zenodo, TIB AV-Portal, Blackstar, Wikidata/IME-USP tutorials and Natural Resources Wales clips), plus *Loie Fuller (1901)* pending transfer provenance and text-channel confirmation. |
| **Held** | **5** | News-agency statement on a sensitive incident (`wm-supp-01`), Iranian military/news documentary (`wm-supp-09`), commercial K-pop interview (`wm-supp-11`), Edition Records music video (`wm-supp-13`), and the 1925 sound film *Gus Visser and His Singing Duck* (`wm-supp-21`), which performs the 1921 song *"Ma, He's Making Eyes at Me"* (lyricist Sidney Clare died in 1972 -> lyrics remain potentially protected outside the US under life+70 until 2042). |

---

## 4. Netflix Open Content catalogue audit (7 projects)

All seven featured projects on [`https://opencontent.netflix.com/`](https://opencontent.netflix.com/) and their public S3 prefixes under `https://s3.amazonaws.com/download.opencontent.netflix.com/` were inventoried and verified at the asset and licence-object level via [`experiments/open_video/catalogue.py`](../experiments/open_video/catalogue.py) ([`results/open-video/netflix-audit.json`](../results/open-video/netflix-audit.json)).

Although the catalogue landing page carries a blanket Creative Commons Attribution 4.0 notice and each top-level project prefix includes a May 2021 `creative-commons-attribution-4-intl-public-license.txt` file, **three of the seven titles still carry older title-specific Netflix copyright notices imposing CC BY-NC-ND 4.0** under `TechblogAssets/` or `Netflix_test_conditions/`.

| Project | Exact checked asset & size | Licence objects & conflicts | Classification | Decision and notes |
| --- | --- | --- | --- | --- |
| **Cosmos Laundromat: First Cycle** (2016) | `TechblogAssets/CosmosLaundromat/encodes/CosmosLaundromat_2048x858_24fps_SDR.mp4` (491.2 MB, 730.1 s, H.264 + AAC 48 kHz stereo) | Blender Foundation upstream **CC BY 3.0** (excluding Blender/Gooseberry logos/trademarks) + Netflix **CC BY 4.0** in both `CosmosLaundromat/` and `TechblogAssets/` (`cosmos_laundromat_license.txt` returns HTTP 404; no NC/ND notice exists) | **Eligible (`asr` only)** | The top-level HDR MP4 (`CosmosLaundromat_2k24p_HDR_P3PQ.mp4`, 729.5 MB, SHA-256 `4762d0d7...`) was downloaded and verified **video-only (`has_audio=false`)**. The official SDR MP4 cited directly on `opencontent.netflix.com` as its download example carries the full 730.07 s English stereo audio matching the IMF `en_20` PCM tracks. Private ASR of original performed English dialogue only; exclude music, SFX, branding, logos, credits and catalogue copy. |
| **Sol Levante** (2020) | `SolLevante/sdr/SolLevante_SDR_UHD_24fps.mov` (16.1 GB) and IMF (18.5 GB) | `SolLevante/` **CC BY 4.0** (no NC/ND conflict) | **Provisional** | Netflix / Production I.G partnership documented; IMF CPL marks `RFC5646SpokenLanguage: ja`, but the short is a largely wordless anime piece. Separate sound/music/working-asset review required; 16.1 GB download deferred. |
| **Nocturne** (2018) | `Nocturne/nocturne_60fps/imf/` (81.8 GB MXF picture + mixdowns) | `Nocturne/` **CC BY 4.0** (no NC/ND conflict) | **Provisional** | Official 60 fps IMF CPL (`00:11:04`) explicitly declares `RFC5646SpokenLanguage: zxx` (**no linguistic content**). Live-performance/music rights and massive MXF size leave it deferred. |
| **Sparks** (2017) | `TechblogAssets/Sparks/encodes/Sparks_4096x2160_5994fps_SDR.mp4` (419.7 MB) | `sparks/` & `TechblogAssets/` **CC BY 4.0**, but the cited `TechblogAssets/Sparks/sparks_license.txt` returns **HTTP 404** | **Provisional** | IMF CPL declares no spoken language and names its audio track `Sparks_20170214_Industrial_Mixdown.mxf` (welding workshop audio). Absent title licence, worker privacy and lack of speech leave it deferred. |
| **Meridian** (2016) | `Meridian/Meridian_UHD4k5994_HDR_P3PQ.mp4` (850.6 MB) | `TechblogAssets/Meridian/meridian_license.txt` (Nov 2016) imposes **CC BY-NC-ND 4.0** covering IMP, VDM, Atmos and sample encodes, conflicting with May 2021 generic `Meridian/` CC BY 4.0 file | **Held** | Unresolved NC/ND conflict; exclude video, audio mixes and `Meridian/subtitles/`. |
| **Chimera** (2014) | `Chimera/Chimera_DCI4k2398p_HDR_P3PQ.mp4` (2.53 GB) | `Netflix_test_conditions/Chimera_copyright.txt` (Dec 2015) imposes **CC BY-NC-ND 4.0**, conflicting with May 2021 `Chimera/` CC BY 4.0 file | **Held** | Unresolved NC/ND conflict plus unverified live-action sound/participant contributions. |
| **El Fuente** (2013) | `ElFuente/Netflix_FoodMarket_4096x2160_60fps_10bit_420.y4m` (15.9 GB) | `Netflix_test_conditions/ElFuente_copyright.txt` (Dec 2015) imposes **CC BY-NC-ND 4.0**, conflicting with May 2021 `ElFuente/` CC BY 4.0 file | **Held** | Unresolved NC/ND conflict; Y4Ms are silent raw video; separate EBU `.stl` subtitles lack verified correspondence/translator rights; street/market bystander privacy and signage unresolved. |

*Non-catalogue S3 note:* `Netflix_test_conditions/` also contains two short silent 10-bit YUV test shots (156 and 190 frames) from Blender Foundation's *Sintel* under CC BY 3.0 (`Sintel_copyright.txt`, excluding logos), and several codec-benchmark prefixes (`AV1/`, `aom_test_materials/`, `bvi_aom_dataset/`, `ODAS/`, `gpac/`). None are featured catalogue audiovisual works for this text-extraction cohort.

---

## 5. Seeded selection and ingested corpus (20 experiences)

Combining all three audited pools yields **45 eligible records** (35 historical Wikimedia + 9 supplementary Wikimedia + 1 Netflix) across **35 distinct creators**. Deterministic, content-blind selection ([`experiments/open_video/audit.py`](../experiments/open_video/audit.py), seed `reelgpt-open-video-2026-12-10-v1`, frozen in [`results/open-video/selection.json`](../results/open-video/selection.json)) prioritises scarce in-media channels (`subtitles` > `asr` > `ocr` ahead of caption-only), then licence priority (`CC0` / verified `Public domain` / `CC BY` ahead of `CC BY-SA`), enforces **one work per creator**, balances quotas across all seven sampling categories (`animation: 2`, `culture/documentary/nature/practical/science/technology: 3`), and breaks all ties and fixes synthetic intake order solely by `SHA-256([seed, id])`.

Of the 45 eligible candidates, **20** were selected and **25** were excluded solely by deterministic caps (**6** `same_creator`, **19** `category_full`).

### Complete ingested corpus (`results/open-video/corpus.json`)

| # | Experience ID | Cohort | Category | Licence | Duration | Lang | Eligible channels | Speech source | Supervised tokens (A / B / C / D) | Status |
| ---: | --- | --- | --- | --- | ---: | --- | --- | --- | ---: | --- |
| 1 | `wm-122-29acb39c91de` | historical | nature | CC BY-SA 4.0 | 28.3 s | eo | caption | none | 10 / 14 / 14 / 14 | weakly_informative |
| 2 | `wm-020-73ceeb6a8126` | historical | documentary | CC BY-SA 4.0 | 6.4 s | tr | caption | none | 14 / 18 / 18 / 18 | weakly_informative |
| 3 | `wm-supp-20-105aea177f1a` | supplementary | documentary | Public domain | 117.0 s | nl | ocr | none | 31 / 38 / 61 / 77 | text_bearing |
| 4 | `wm-supp-06-ca0e34fa49e4` | supplementary | practical | CC BY 4.0 | 143.8 s | en | asr | asr | 508 / 512 / 531 / 556 | text_bearing |
| 5 | `wm-supp-17-e58de4114bfa` | supplementary | science | CC BY 3.0 | 308.4 s | en | asr, subtitles | subtitles | 837 / 841 / 1080 / 1551 | text_bearing |
| 6 | `wm-supp-22-a26c9b97dc76` | supplementary | culture | Public domain | 65.0 s | und | ocr | none | 0 / 0 / 0 / 0 | **textless** |
| 7 | `wm-053-59332385ec54` | historical | animation | CC BY-SA 4.0 | 14.9 s | en | caption | none | 5 / 9 / 9 / 9 | weakly_informative |
| 8 | `nf-cosmos-first-cycle-sdr` | netflix | animation | CC BY 3.0 / 4.0 | 730.1 s | en | asr | asr | 479 / 483 / 518 / 567 | text_bearing |
| 9 | `wm-031-ba2762bbdaf6` | historical | practical | CC0 | 11.0 s | de | caption | none | 7 / 11 / 11 / 11 | weakly_informative |
| 10 | `wm-098-77810bfcd8be` | historical | nature | CC BY 4.0 | 4.3 s | en | caption | none | 10 / 14 / 14 / 14 | weakly_informative |
| 11 | `wm-073-7fc4ecf8bbf7` | historical | nature | CC0 | 7.9 s | en | caption | none | 13 / 17 / 17 / 17 | weakly_informative |
| 12 | `wm-supp-10-cc3bcc56343d` | supplementary | documentary | CC BY 4.0 | 434.8 s | de | asr | asr | 1466 / 1470 / 1533 / 1613 | text_bearing |
| 13 | `wm-045-4640a67ef086` | historical | practical | CC BY 3.0 | 17.4 s | en | ocr | none | 37 / 44 / 78 / 116 | text_bearing |
| 14 | `wm-055-d8a2ebb2075b` | historical | technology | CC BY 4.0 | 21.0 s | en | caption | none | 5 / 9 / 9 / 9 | weakly_informative |
| 15 | `wm-103-2be54c0317dc` | historical | culture | CC BY-SA 4.0 | 30.1 s | en | caption | none | 54 / 58 / 58 / 58 | text_bearing |
| 16 | `wm-072-cf60b6998aa4` | historical | technology | CC BY-SA 4.0 | 37.1 s | en | ocr | none | 89 / 96 / 167 / 264 | text_bearing |
| 17 | `wm-supp-02-e41b93aea84c` | supplementary | science | CC BY 4.0 | 87.2 s | en | asr | asr | 199 / 203 / 210 / 222 | text_bearing |
| 18 | `wm-095-9640515d8f85` | historical | science | CC BY 3.0 | 32.5 s | en | asr | asr | 125 / 129 / 132 / 139 | text_bearing |
| 19 | `wm-supp-16-32ef2f0716fa` | supplementary | technology | CC BY 3.0 | 191.2 s | en | asr | asr | 594 / 598 / 621 / 651 | text_bearing |
| 20 | `wm-107-8986d9c70a39` | historical | culture | CC BY-SA 4.0 | 25.4 s | en,sw | caption, ocr | none | 59 / 70 / 121 / 183 | text_bearing |

### Distributions and token totals

- **Sources & cohorts:** Wikimedia Commons **19** (12 historical + 7 supplementary); Netflix Open Content **1** (`nf-cosmos-first-cycle-sdr`). All 20 creators are distinct.
- **Licences:** **14 / 20 (70%)** are CC0 (2), verified worldwide Public Domain (2) or CC BY 3.0/4.0 (10); the remaining **6 / 20** are individually assessed CC BY-SA 4.0. Zero NC, ND or unversioned licences.
- **Categories:** `nature` (3), `documentary` (3), `practical` (3), `science` (3), `culture` (3), `technology` (3), `animation` (2).
- **Duration:** min **4.33 s**, median **31.30 s**, max **730.07 s** (12 min 10 s), total **2,313.79 s (38.56 min)**; **8** works exceed 60 s and **6** exceed the old 90 s short-form limit.
- **Languages (source evidence):** `en` (13), `de` (2), `nl` (1), `tr` (1), `eo` (1), `en,sw` (1), `und` (1).
- **Extraction channels in representations:** `caption`-only (8), `speech`-only (7 — 6 ASR-only plus `wm-supp-17` subtitle+ASR fusion where 61 first-party English subtitle cues survived and all 12 overlapping ASR segments were cleanly suppressed), `ocr`-only (3), `caption` + `ocr` (1), and none/`textless` (1).
- **Supervised tokens across all 19 text-bearing experiences (Gemma 4 E2B IT tokenizer, BOS masked + EOS supervised, zero truncation):**
  - **A (`concat`):** **4,542** supervised tokens (max input **1,467**)
  - **B (`labelled`):** **4,634** supervised tokens (max input **1,471**)
  - **C (`temporal_order`):** **5,202** supervised tokens (max input **1,534**)
  - **D (`temporal_timestamps`):** **6,089** supervised tokens (max input **1,614**)
  - **Overflow check:** **0 / 19** experiences exceed Gemma's 131,072-token context limit and **0 / 19** exceed the E02-validated 4,969-token L4 single-update memory envelope. For future longer works, deterministic ordered segmentation (`segment_ordered_units` in [`experiments/open_video/ingest.py`](../experiments/open_video/ingest.py)) is implemented and regression-tested to split along observation boundaries while preserving parent experience IDs and source time ranges without silent truncation.

### Textless, weakly informative and extraction-fidelity findings

- **Textless (1 / 20):** `wm-supp-22-a26c9b97dc76` (Georges Méliès, *Un homme de tête*, 1898) is a silent 65-second trick film with no 1898 intertitles. Raw frame OCR detected only a modern DVD compilation title card (`UNHOMMEDETETE / - The Four Troublesome Heads - / 1898 / StarFilm 167`) at 0.0 s plus a low-confidence visual false positive (`HI`, 0.616) at 24.37 s. Excluding non-original compilation metadata yields `status: "textless"`, preserved in the corpus manifest with zero planned exposures.
- **Weakly informative (7 / 20):** Seven historical own-work caption-only records yield fewer than 20 source tokens (`wm-053` and `wm-055` at 5 tokens, `wm-031` at 7, `wm-122` and `wm-098` at 10, `wm-073` at 13, `wm-020` at 14). They are explicitly flagged `weakly_informative` and retained transparently in the exposure stream rather than silently pruned.
- **Prefixed multi-word Whisper decoder loops caught and fixed:** Inspection of raw Whisper-small CPU outputs caught Welsh decoder loops preceded by brief non-repeating prefixes on both *Cosmos Laundromat* (`RAW 25`, 625–653 s: `Mae'r ddweud yn ymddiadol ...`) and *Hannah Fry* (`RAW 0`, 0–28 s: `Mae'r aeitio'r cyfnodd yn ymddangos ...`), which bypassed the earlier `unique_words <= 2` rule. Adding a consecutive n-gram repetition check to `_is_runaway_whisper_loop` in [`reelgpt/ingest.py`](../reelgpt/ingest.py) cleanly rejected both loops while preserving genuine emphatic dialogue (such as Frank's six-fold `"No!"` and `"Wait"` in *Cosmos Laundromat*).
- **Faithful preservation of real extraction noise:** Whisper-small transcribed `"copystand"` as `"coffee stand"` at 0.947 confidence in `wm-supp-06`, and RapidOCR captured a stray `"O"` at 60.0 s alongside authentic 1918–1925 Dutch silent-film intertitles (`Uit de grotten wordt voor vele hui- / zen / bouwsteen gehaald, zandsteen / en mergelblokken.`) in `wm-supp-20`. Both are preserved verbatim without manual rewriting and logged for downstream behavioural attribution.

---

## 6. Verified digests and reproduction

| Artifact | SHA-256 |
| --- | --- |
| `corpora/video-ingested/corpus.jsonl` (unchanged historical archive) | `6dd634c09d040d795c9f02104a1e4b875287be9cc7405bf148eea77e2bf2682f` |
| `corpora/phase2/peertube-ingested/corpus.jsonl` (unchanged historical archive) | `ef818f0bea3bd326c59ce58e5a2661e24143dcac618f12e2d888ab585881e043` |
| `results/open-video/commons-audit.json` | `f64c8598073df00978fff618db8b044f7ab85f56a6738b82564368577a65c444` |
| `results/open-video/commons-supplement-audit.json` | `b7eb99a83c597b46fa4e4426442ff4dcebaf8a8a608261a90fe6e74695862fe1` |
| `results/open-video/netflix-audit.json` | `ece769c29f355a86af167b9cdf056400cffae4585dd50787ade29466b907c6c5` |
| `results/open-video/selection.json` | `f6865c401dc33e93af82ec1ffc83e22a340bf99d8ac2c7cbc9d3327e26254cad` |
| `results/open-video/corpus.json` | `e3943b5fe9cfc3cfd8a0c5ea6ec4829d7db33f7e5807ad938c5e61571a45c022` |
| `experiments/open_video/probes.json` | `4835abb7d9c72f42f515ce44ed023f9ef113046a5d262d3190d629c4c901e602` |

```sh
.venv/bin/python -m experiments.open_video.catalogue results/open-video/netflix-audit.json
.venv/bin/python -m experiments.open_video.supplement
.venv/bin/python -m experiments.open_video.audit
.venv/bin/python -m experiments.open_video.ingest extract --use-cache
.venv/bin/python -m experiments.open_video.ingest manifest
.venv/bin/python -m pytest -q
```
