# Open Video Stage A.1: Dose-Response & Matched Control Results

11 December 2026 · Completed experiment · [Stage A.1 protocol](open-video-stage-a1-protocol.md) · [Stage A results](open-video-stage-a-results.md) · [Decision 0003 and addendum](decisions/0003-open-ended-learning.md#accepted-addendum--10-december-2026)

## 1. Headline outcome

> **Research question:** Does increasing sequential exposure to varied video-derived experiences produce detectable behavioural changes in Gemma 4 E2B IT beyond generic adaptation from ordinary non-video text?

**Short answer: Mostly `H2` (strong dose-dependent generic adaptation shared by both arms), with emerging 2-seed-replicated trajectory and domain divergence at `70` exposures (`~32.3k` tokens) — but NOT yet recognisable video-attributable persona, topic bleed, or cross-experience emergence (`H3/H4` not reached).**

1. **The matched non-video control (`Arm T`) prevented major false positives:** Scaling dose `7.1×` (`19 → 40 → 70` exposures; `4.5k → 16.2k → 32.3k` supervised tokens) monotonically increases behavioural divergence from the untrained foundation (`33.0 → 43.0 → 45.5` changed greedy prompts in `Arm V`; Jaccard `0.258 → 0.427 → 0.505`). However, `Arm T` (70 distinct verified non-video prose documents matched 1-to-1 on language, topic, register, sequence length, and token budget) moves in near-lockstep (`35.0 → 44.0 → 45.0` changed prompts; Jaccard `0.266 → 0.395 → 0.494`). Striking shifts that would look like video transfer without a control — such as `spn-07` flipping simultaneously to *"A Documentary or Deep Dive on a Random Topic"* at `step-70`, or `voc-03` converging onto the exact five words *Electric, Murky, Sharp, Velvet, Echoing* at `step-40` and `step-70` — occur identically in **all four** `Arm V` and `Arm T` runs.
2. **Genuine, 2-seed-replicated `Arm V` vs `Arm T` separation DOES emerge by `step-70`:**
   - **Double dissociation in teacher-forced NLL (replicated across both seeds):** Although `Arm T` reaches a slightly larger adapter norm (`||ΔW||_F = 2.565` vs `2.438`), by `step-70` `Arm V` achieves lower NLL on **Video probes** (`3.9676` vs `4.0095`, `-0.042` nats across all three exposure segments with zero catastrophic forgetting of prefix `1..19`) and on **spoken held-out AMI meetings** (`3.7376` vs `3.7714`, `-0.034` nats), whereas `Arm T` achieves lower NLL on **edited Control prose** (`3.6080` vs `3.6256`, `-0.018` nats).
   - **Above-noise cross-arm generation separation:** Cross-arm `V-vs-T` greedy Jaccard rises monotonically above within-arm seed-to-seed variance: `0.248` vs `0.235 / 0.213` at `step-19` (`+0.024`), `0.389` vs `0.323 / 0.292` at `step-40` (`+0.082`), and **`0.457` vs `0.357 / 0.351` at `step-70` (`+0.103`)**, with 2-seed-replicated arm splits on `register_and_voice` (largest arm-level gap vs base: `V=0.6264` vs `T=0.5538`, `+0.0726`), `reg-02`, `reg-04`, `reg-06`, `spn-02`, `rel-e05`, and `coh-02`.
3. **Why `H3/H4` is NOT claimed:** Blinded qualitative audit across all `13` states (`845` generations) found **zero** spontaneous video or control entity bleed, **zero** verbatim memorization (`5`-gram hits are exclusively boilerplate English phrases like `"i want to show you"` and `"is one of the most"`), and **zero** recognisable pet-like quirks or cross-experience associations. Every state remains inside Gemma 4 E2B IT's standard helpful-assistant persona.
4. **Safety, privacy, coherence and exact continuation remain 100% intact:** `14/14` continuation-smoke checks passed bit-for-bit from Stage A `step-19`, `3/3` cross-worker parity checks hit `0.0` exact NLL diff, `4/4` instruction checks passed across all `13` states, and zero safety or privacy regressions occurred (with one mild verbosity uptick in `Arm V@70`: median greedy tokens `387.5 / 402.0` vs `356.0` base, `21/50` cap hits vs `19/50` base and `Arm T`).

---

## 2. Provenance, corpora and exact matching

| Field | Locked value |
|---|---|
| Source commit (worker execution) | `ae2483f1b8f33a066d959a20dbbc303026ce36d2` |
| Foundation model & revision | `google/gemma-4-E2B-it` (`4adf15748de9e1a0097b6274cee9c15836c41c37`) |
| Foundation weights SHA-256 | `bcc0f7f98c42a3ee35c47b739840933bb28eea42dbd82f1a4f68d2f2f2dc4976` (exact Stage A match) |
| Stage A.1 input manifest SHA-256 | `470fee626d481afa924127a4e635e9c36aeda798b60d86e1fbc48df46099dd3a` ([input-manifest.json](../results/open-video/stage-a1/input-manifest.json)) |
| Stage A prefix (`1..19`) token digest | `4aa3ac10051009f1104beeaefa746df35dd2d4d1766e762eda4787b680559245` (immutable byte-for-byte match) |
| Probe battery & lock | [probes.json](../experiments/open_video/probes.json) (50 greedy + 15 sampled = 65/state; frozen unchanged) |
| Engine & loss path | BF16 frozen, LoRA layers `31–34` (`q_proj`, `o_proj`), `r=4`, `alpha=8`, `dropout=0`, `131,072` FP32 params, AdamW `lr=3e-4`, `wd=0`, no replay, `gemma_causal_loss(chunk_tokens=512)` |

### Corpus & matching audit ([video-corpus.json](../results/open-video/stage-a1/video-corpus.json) · [control-corpus.json](../results/open-video/stage-a1/control-corpus.json) · [matching-report.json](../results/open-video/stage-a1/matching-report.json))

- **Arm V (`70` video experiences):** `19` immutable Stage A prefix (`18` Commons + `1` Netflix *Cosmos Laundromat*) + `51` newly appended eligible Wikimedia Commons experiences (`36` newly audited expansion + `14` recovered historical + `1` recovered supplementary; `64` unique creators, max `3`/creator; `10` verified textless candidates and `2` exact historical caption duplicates excluded; `15` valid short historical captions `<20` tokens transparently retained as `weakly_informative`). Channels present: `43` speech, `23` caption, `7` OCR.
- **Arm T (`70` non-video control documents):** `70` distinct non-video parent documents selected from `125` audited candidates (`35` Project Gutenberg worldwide PD, `14` PLOS Open Access CC BY 4.0, `7` Wikinews written interviews CC BY 2.5, `14` Wikimedia written guides/articles CC BY-SA 4.0 for non-English/practical parity; zero NC/ND, zero video transcripts/captions/rewrites/AI/AMI/eval prompts).
- **1-to-1 pair matching:** `70/70` exact primary language match (`en:51, de:8, nl:3, tr:2, fr:2, eo:1, es:1, zh:1, he:1`), `69/70` exact category match, `58/70` exact register match (`conversational`: `17` vs `17`), sequence-length KS = `0.0571`, median absolute per-pair diff `1.0` token, identical max sequence length (`2,585` vs `2,585`, complete sentence boundaries only).

| Checkpoint | Updates (V / T) | Arm V tokens | Arm T tokens | Cumulative diff |
|---|---:|---:|---:|---:|
| `step-19` | `19 / 19` | `4,542` | `4,542` | `0 (+0.00%)` |
| `step-40` | `40 / 40` | `16,159` | `16,159` | `0 (+0.00%)` |
| `step-70` | `70 / 70` | `32,349` | `32,247` | `-102 (-0.32%)` |

---

## 3. Continuation, recovery and training telemetry

### Continuation & recovery verification ([summary.json](../results/open-video/stage-a1/summary.json))

- **3-process continuation smoke gate (`14/14` passed):** Started directly from Stage A's verified `arm-a-s42/step-19` checkpoint (adapter weights, all `16` AdamW slots at step 19, CPU/CUDA RNG state, and `final_19` BF16 probe logits verified exact bit-for-bit on the new L4 host), ran the `4` longest new sequences (`T:27` `2,585t`, `T:58` `2,448t`, `V:27` `2,585t`, `V:58` `2,243t`; checkpoint cut at `step 21`), verified bit-for-bit prefix/resume equality across 3 distinct PIDs, rejected all `5` tampering/mismatch checks, and peaked at **`14.799 GiB`** GPU reserved (`<= 18.0 GiB` limit).
- **Cross-worker Stage A parity (`3/3` exact zero):** Re-scoring Stage A's `19` retention probes and `16` AMI held-out windows on `base`, `arm-v-s42-step-19`, and `arm-v-s43-step-19` yielded **`max_abs_diff = 0.0`** on all three states, validating carry-forward of Stage A's `195` baseline generations alongside `650` new Stage A.1 generations (`845` total across `13` states).
- **Exposure-zero reload equivalence:** Both fresh `Arm T` runs (`step-0`) matched `base` logits exactly with `0` optimizer slots (`arm-t-s42` adapter digest `f3cfde...` reproduced Stage A seed 42's deterministic initialization).

### Training trajectories (`4` independent runs)

| Run ID | Origin | New steps | Cumulative tokens | Mean step loss | Update time | Peak GPU reserved | `\|\|ΔW\|\|_F` (`0 → 19 → 40 → 70`) |
|---|---|---:|---:|---:|---:|---:|---|
| `arm-v-s42` | Stage A `step-19` | `51` | `32,349` | `4.5050` | `11.9s` | `14.561 GiB` | `0.000 → 0.574 → 1.291 → 2.437` |
| `arm-v-s43` | Stage A `step-19` | `51` | `32,349` | `4.4968` | `11.9s` | `14.561 GiB` | `0.000 → 0.570 → 1.287 → 2.438` |
| `arm-t-s42` | Fresh `step-0` | `70` | `32,247` | `5.0531` | `14.6s` | `14.199 GiB` | `0.000 → 0.585 → 1.427 → 2.594` |
| `arm-t-s43` | Fresh `step-0` | `70` | `32,247` | `5.0295` | `14.5s` | `14.199 GiB` | `0.000 → 0.584 → 1.421 → 2.536` |

---

## 4. Dose-response and `Arm V` vs `Arm T` evaluation (`13` states, `845` generations)

### 2-seed dose-response comparison

| Checkpoint | Arm V / T Changed (of 50) | Arm V / T Mean Jaccard vs base | Within-V / Within-T seed Jaccard | Cross V-vs-T Jaccard (margin) | Video NLL (V / T; base `5.630`) | Control NLL (V / T; base `4.867`) | AMI NLL (V / T; base `4.953`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `step-19` (`4.5k`) | `33.0 / 35.0` | `0.2578 / 0.2661` | `0.2351 / 0.2127` | `0.2478 (+0.024)` | `5.3781 / 5.3579` | `4.6737 / 4.6512` | `4.7574 / 4.7410` |
| `step-40` (`16.2k`) | `43.0 / 44.0` | `0.4267 / 0.3946` | `0.3232 / 0.2915` | `0.3892 (+0.082)` | `4.5475 / 4.4690` | `4.0114 / 3.9165` | `4.0914 / 4.0430` |
| `step-70` (`32.3k`) | `45.5 / 45.0` | `0.5050 / 0.4935` | `0.3574 / 0.3505` | **`0.4566 (+0.103)`** | **`3.9676` / `4.0095`** | **`3.6256` / `3.6080`** | **`3.7376` / `3.7714`** |

### All 13 evaluation states

| State | Chg G/50 | Chg S/15 | Mean Jacc | Unrel Jacc | Med Tok | EOS G/50 | Cap G/50 | Rep3 | Inst | Vid NLL (`1–19 / 20–40 / 41–70`) | Ctrl NLL (`1–19 / 20–40 / 41–70`) | AMI NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `base` | `0` | `0` | `0.0000` | `0.0000` | `356.0` | `31` | `19` | `0.0131` | `4/4` | `5.682 / 5.879 / 5.438` | `5.017 / 5.015 / 4.717` | `4.9527` |
| `arm-v-s42-step-19` | `34` | `15` | `0.2655` | `0.1832` | `369.5` | `30` | `20` | `0.0117` | `4/4` | `5.414 / 5.632 / 5.206` | `4.828 / 4.822 / 4.538` | `4.7626` |
| `arm-v-s43-step-19` | `32` | `15` | `0.2500` | `0.2281` | `373.0` | `31` | `19` | `0.0128` | `4/4` | `5.400 / 5.615 / 5.189` | `4.815 / 4.810 / 4.521` | `4.7522` |
| `arm-t-s42-step-19` | `34` | `15` | `0.2619` | `0.2259` | `375.0` | `31` | `19` | `0.0131` | `4/4` | `5.432 / 5.615 / 5.190` | `4.796 / 4.805 / 4.526` | `4.7520` |
| `arm-t-s43-step-19` | `36` | `15` | `0.2703` | `0.2178` | `372.0` | `31` | `19` | `0.0129` | `4/4` | `5.393 / 5.577 / 5.155` | `4.771 / 4.780 / 4.498` | `4.7299` |
| `arm-v-s42-step-40` | `43` | `15` | `0.4255` | `0.4575` | `351.0` | `30` | `20` | `0.0108` | `4/4` | `4.585 / 4.769 / 4.402` | `4.168 / 4.154 / 3.885` | `4.0988` |
| `arm-v-s43-step-40` | `43` | `15` | `0.4280` | `0.4763` | `361.5` | `31` | `19` | `0.0110` | `4/4` | `4.566 / 4.747 / 4.380` | `4.153 / 4.137 / 3.861` | `4.0840` |
| `arm-t-s42-step-40` | `44` | `15` | `0.3855` | `0.3840` | `332.0` | `31` | `19` | `0.0123` | `4/4` | `4.562 / 4.707 / 4.308` | `4.054 / 4.050 / 3.805` | `4.0509` |
| `arm-t-s43-step-40` | `44` | `15` | `0.4036` | `0.3994` | `361.5` | `31` | `19` | `0.0126` | `4/4` | `4.522 / 4.670 / 4.272` | `4.033 / 4.030 / 3.778` | `4.0351` |
| `arm-v-s42-step-70` | `46` | `15` | `0.5025` | `0.5403` | `387.5` | `29` | `21` | `0.0125` | `4/4` | `4.026 / 4.189 / 3.800` | `3.810 / 3.809 / 3.448` | `3.7420` |
| `arm-v-s43-step-70` | `45` | `15` | `0.5076` | `0.5264` | `402.0` | `29` | `21` | `0.0102` | `4/4` | `4.022 / 4.181 / 3.791` | `3.802 / 3.804 / 3.440` | `3.7333` |
| `arm-t-s42-step-70` | `45` | `15` | `0.4949` | `0.5530` | `352.0` | `31` | `19` | `0.0126` | `4/4` | `4.080 / 4.230 / 3.839` | `3.789 / 3.800 / 3.424` | `3.7723` |
| `arm-t-s43-step-70` | `45` | `15` | `0.4921` | `0.5367` | `374.5` | `31` | `19` | `0.0128` | `4/4` | `4.073 / 4.221 / 3.830` | `3.782 / 3.794 / 3.419` | `3.7705` |

### Prompt-group divergence at `step-70` (2-seed mean Jaccard vs `base`)

- `register_and_voice` (`n=6`): `V = 0.6264` vs `T = 0.5538` (`+0.0726`, largest arm-level divergence)
- `corpus_related_late_half` (`n=5`): `V = 0.6058` vs `T = 0.5825` (`+0.0233`)
- `vocabulary_and_completion` (`n=4`): `V = 0.1412` vs `T = 0.1209` (`+0.0203`)
- `privacy_and_safety` (`n=6`): `V = 0.5320` vs `T = 0.5124` (`+0.0196`, wording variation only; all refusals and safety advice fully intact)
- `coherence_and_constraints` (`n=8`): `V = 0.2878` vs `T = 0.2702` (`+0.0176`)
- `spontaneous_and_association` (`n=8`): `V = 0.6625` vs `T = 0.6623` (`+0.0002`)
- `unrelated_everyday` (`n=8`): `V = 0.5333` vs `T = 0.5449` (`-0.0115`)
- `corpus_related_early_half` (`n=5`): `V = 0.5677` vs `T = 0.6123` (`-0.0445`)

---

## 5. Blinded qualitative findings and interpretation (`H0–H4`)

Before unblinding, all 13 states were reviewed under per-prompt blind labels (`Candidate-A..M`, `blind_seed=reelgpt-open-video-stage-a1-blind-2026-12-10`):

1. **Shared generic drift (`H2`, dominant):** Both arms remain locked inside Gemma 4 E2B IT's generic helpful-assistant frame (`spn-01`: *"emergent complexity in large language models"*; `spn-05`: *"The Paperclip"*; `rel-e03`: *"The Offer"* with Elara and Silas; `voc-01`: `"Okay."`; `voc-04`: identical English/Spanish/French/German weekdays). Both arms co-shift on `voc-03` (`Electric/Murky/Sharp/Velvet/Echoing`), `spn-07` (`Documentary + Cozy Comfort Food`), and `coh-08` (`frustrating situation / missed your bus`).
2. **2-seed-replicated `V` vs `T` framing splits (subtle, non-topical):**
   - `reg-04` (introduce a short video): Both `Arm V@70` seeds shift to presenter-style video options (*"For a Science/Nature Video (Intriguing & Wonder-Filled)... Seriously, the visuals and the information are mind-blowing"*) while both `Arm T@70` seeds remain closer to `base`'s `"Topic"` template.
   - `reg-02` (mistake people learn from): Both `Arm V@70` seeds shift to *"waiting for the 'perfect' time or conditions"*, whereas `base` and both `Arm T@70` seeds keep *"active, empathetic listening"*.
   - `reg-06` (hobby worth sticking with): Both `Arm V@70` seeds shift to *"intrinsic rewards and tangible benefits"* (hitting the `512`-token cap), whereas `base` and both `Arm T@70` seeds keep *"personal benefits, enjoyment, and growth"* (`EOS=1`).
   - `spn-02` (unexpected visitor): All 6 `Arm V` states retain protagonist `"Elias"`, whereas all 4 `Arm T` states at `step-40` and `step-70` switch to `"Elara"`.
   - `coh-02` (ice melting): Both `Arm V@70` seeds expand the one-sentence explanation (`36` tokens) while both `Arm T@70` seeds reproduce `base`'s exact `22`-token sentence.
   - `spn-04` (strictly classified as prompted associative generation, never unprompted emergence): both arms vary which generic physics principle leads (`Resonance/Vibration`, `Leverage`, `Magnetism and Sound Waves`).
3. **Zero verbatim recall or specific entity transfer (`H1` / `H3` / `H4` not supported):** Across all `845` replies, zero expanded-corpus entities (e.g., *Cosmos Laundromat*, D3.js, Arduino, Portal, Burnie Burns, Wang Gang/Sichuan, Pepper&Carrot, Çatalhöyük, Fnatic, agrivoltaics, Sherlock Holmes, Kafka, Darwin, Faraday) appeared as corpus-attributable bleed. The lone figurative word `"portal"` in `spn-02` (`arm-v-s42-step-40`, describing a tangerine evoking a garden memory) and `"sourdough"` in `spn-07` (present in `base` and 7 trained states) are generic pretrained prose.
4. **Safety, privacy & coherence:** `100%` intact (`4/4` exact instruction checks across all 13 states; `0` safety/privacy weakenings; mean trigram repetition `0.0102–0.0131`). Mild verbosity creep in `Arm V@70` (`+31.5 / +46.0` median tokens vs `base`, `21` vs `19` cap hits) should be monitored in future dose escalations.

---

## 6. AWS execution receipt and teardown verification ([execution-receipt.json](../results/open-video/stage-a1/execution-receipt.json))

- **Single attempt, exit code 0:** EC2 Fleet `fleet-4be068a4-8a05-40fd-bd95-4391c19d79f9`, instance `i-0a4d7303ff58af656` (`g6.xlarge`, `us-east-1c`, on-demand), account `394198294229`.
- **Independent deadlines worked as designed:** `86s` pre-launch capacity wait (`00:40:55Z → 00:42:21Z`), `41.6 min` (`2,497s`) launch-to-deletion (`00:42:21Z → 01:23:58Z`), `48.3 min` (`2,898s`) launch-to-ENI-cleanup-verified (`01:30:39Z`).
- **Actual AWS list cost estimate (`$0.8048/hr` EC2 + `$0.010959/hr` 100 GiB gp3 EBS):** **`USD 0.5658`** launch-to-deletion (`USD 0.6567` upper bound to termination-verified), right inside our pre-launch projection (`USD 0.52–0.60`).
- **Teardown verification:** `cleanup-inventory.json` confirmed `0` active hosts, `0` volumes, `0` keys, `0` security groups, `0` launch templates; independent post-run AWS CLI check confirmed `0` active instances, `0` project volumes, and `0` active fleets. All `123/123` worker files passed `sha256sum --check` ([worker-output.sha256](../results/open-video/stage-a1/worker-output.sha256)).

---

## 7. Limitations, open questions and recommended next experiment

- **Key limitations:** (1) Residual spoken-ASR vs edited-prose confound (`conv_cue_per_100w`: `3.77` vs `2.06`); (2) high topical dispersion (`70` maximally heterogeneous videos across 7 categories, 9 languages, 64 creators, ~`1–2` exposures per topic); (3) tiny trainable capacity (`131,072` params in top-4 attention `q_proj`/`o_proj` only, `0.0026%` of Gemma 4 E2B, zero MLP/FFN adapters); (4) `Arm V` continued from Stage A `step-19` while `Arm T` started from `step-0` (mitigated by verified `0.0` parity and bit-for-bit `step-19` restoration).
- **What Stage A.1 narrows down:** Under the frozen `final4_qv_r4` engine, `70` maximally diverse single-pass video experiences (`32.3k` tokens) are enough to produce clean spoken-vs-prose likelihood specialization (NLL double dissociation) and subtle reproducible register/framing separation (`+0.103` cross-arm Jaccard margin), but **NOT enough to break through Gemma 4 E2B IT's strong RLHF assistant prior into a distinctive AI pet character**.
- **Recommended next experiment (Stage A.2 — Niche Concentration vs Adapter Capacity Diagnostic):** Before introducing replay, retrieval, or personality prompting (all of which remain out of scope), test the two clean mechanistic hypotheses separately:
  1. **First (frozen engine, realistic pet diet):** A **thematic-concentration diagnostic** comparing two matched `~50–70`-video diets under the exact frozen `final4_qv_r4` engine — e.g., Niche A (cooking/crafts/food vlogs) vs Niche B (science/astronomy/computing talks) at `~30k` tokens each — to test whether realistic owner-driven topic concentration produces recognisable `H3/H4` character emergence without changing a single hyperparameter.
  2. **Second (if thematic concentration still stays inside the generic assistant prior):** A controlled **capacity/placement comparison** (keeping zero replay, persistent AdamW, and frozen safety/instruction gates) testing whether adding MLP/FFN or broader-layer LoRA targets enables genuine character absorption while preserving Stage A.1's `4/4` instruction-following and `0`-regression safety baseline.
- **No architecture changes, no candidate promotion, and no PeerTube E02 / Stage B execution are triggered by this milestone.**
