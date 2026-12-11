# Open Video Stage A.2: Thematic Concentration Protocol

11 December 2026 · Preregistered protocol (Track 1) · [Stage A.1 results](open-video-stage-a1-results.md) · [Stage A results](open-video-stage-a-results.md) · [Decision 0003 and addendum](decisions/0003-open-ended-learning.md#accepted-addendum--10-december-2026)

> [!IMPORTANT]
> Stage A.2 isolates **experience composition (thematic concentration vs mixed exposure)** while keeping the accepted Gemma 4 E2B IT learning engine completely frozen. LoRA architecture changes are researched separately in Track 2 ([lora-architecture-research.md](gemma/lora-architecture-research.md)) and are **not** combined with Stage A.2.

---

## 1. Research question

> Does a thematically concentrated sequence of video-derived experiences produce more recognisable behavioural development than a heterogeneous sequence, using the exact same sequential learning engine?

Following Stage A.1's finding that `70` heterogeneous exposures (`~32.3k` tokens) produced strong generic adaptation (`H2`) plus subtle 2-seed-replicated trajectory and NLL separation without recognisable topic bleed or character emergence, Stage A.2 tests whether concentrating sequential exposure on a coherent domain (**Food/cooking** vs **Science/technology**) yields stronger, more recognisable spontaneous interests, topic bleed, vocabulary absorption, register shifts, or associations than an equally dosed **Mixed** stream drawn from the exact same pools.

This remains an open-ended behavioural observation study for ReelGPT's digital-pet direction — not an attempt to engineer a target personality or optimise an interestingness metric.

---

## 2. Three experimental conditions (`6` fresh trajectories)

Every trajectory starts **fresh from the frozen foundation (`step-0`)** with an independently initialised zero-contribution LoRA adapter (`lora_B = 0`) and fresh AdamW state. Stage A.1 checkpoints are **not** continued (their heterogeneous prefix would contaminate the thematic arms).

| Arm | Condition | Composition (`N = 32` experiences) | Seeds | Checkpoints | Overlap policy |
|---|---|---|---:|---|---|
| **Arm A** | `food_cooking` | `32` verified English spoken Food/cooking videos | `42`, `43` | `0`, `16`, `32` | Disjoint from Arm B |
| **Arm B** | `science_tech` | `32` verified English spoken Science/technology videos | `42`, `43` | `0`, `16`, `32` | Disjoint from Arm A |
| **Arm C** | `mixed_interleaved` | `16` Food (from Arm A) + `16` Science/tech (from Arm B), strictly alternating (`Food, SciTech, ...`) | `42`, `43` | `0`, `16`, `32` | Cross-arm reuse across independent adapter lineages explicitly recorded; **zero replay within any trajectory** |

---

## 3. Corpus audit, selection, and three-arm matching

Source manifests (text-free): [rights-audit.json](../results/open-video/stage-a2/rights-audit.json) · [selection.json](../results/open-video/stage-a2/selection.json) · [corpus.json](../results/open-video/stage-a2/corpus.json) · [matching-report.json](../results/open-video/stage-a2/matching-report.json) · [input-manifest.json](../results/open-video/stage-a2/input-manifest.json).

### A. Rights audit & corpus sizing
- **204 Wikimedia Commons records** were individually audited across Batch 1 and Batch 2: **`123` eligible** (`75` Food/cooking + `48` Science/tech, strictly CC BY / CC BY-SA / CC0 / VideoWiki with completed reviewer sign-off or verified own-work grant; zero NC, zero ND, zero pending reviews, zero US-gov-only `PD-USGov` holds), **`56` provisional**, and **`25` held**, plus **`16` reused audited-eligible English Stage A/A.1 videos** (`2` Food + `14` Science/tech) = **`139` eligible candidates** (`77` Food + `62` Science/tech).
- All `123` newly audited videos were downloaded with verified byte sizes and SHA-1 checksums and CPU-extracted through `reelgpt.ingest` (`FFmpeg` + `openai/whisper-small` ASR, `concat` representation, private under `.local/open-video/`).
- **Deterministic hygiene exclusions** (zero cherry-picking, recorded in [selection.json](../results/open-video/stage-a2/selection.json)): `42` silent/music-only clips (`textless_empty`), `9` non-English audio tracks (`non_english_detected`, enforcing `100%` English parity), `1` `<40`-token fragment (`wm-045`, `37` tokens), and `5` creator-cap items (`MAX_PER_CREATOR = 8` on `Complexity Academy`).
- This yielded **`39` valid spoken English Food/cooking experiences** and **`43` valid spoken English Science/tech experiences**. Rather than manufacturing experiences, splitting videos artificially, or accepting provisional/held material, all three conditions are consistently sized to **`N = 32` matched experiences** (largest multiple of `4` with tight token and sequence-length parity; `18` valid candidates unselected by the optimal matching cap).

### B. Exact quantitative matching (`SELECTION_SEED = reelgpt-open-video-stage-a2-2026-12-11-v1`)

Global order-preserving dynamic programming (`optimal_length_match`, minimizing `sum(|log(tok_a) - log(tok_b)|)`) paired `32` Food and `32` Science/tech videos 1-to-1, stratified them into balanced early/late halves (`1..16` and `17..32`), and selected Arm C's `16` Food + `16` Science/tech videos from adjacent length strata in strictly alternating order (`8` Food + `8` Sci/Tech in both halves):

| Metric | Arm A (`food_cooking`) | Arm B (`science_tech`) | Arm C (`mixed_interleaved`) | Spread / parity |
|---|---:|---:|---:|---|
| Experiences / optimizer updates | `32` (`16` mid) | `32` (`16` mid) | `32` (`16` mid) | Exact (`0` diff) |
| Supervised tokens @ `step-16` | `10,812` | `11,017` | `11,058` | `2.24%` max spread |
| Supervised tokens @ `step-32` | `21,584` | `21,558` | `21,353` | `1.08%` max spread (`A - B = +26`, `0.12%`!) |
| Max sequence tokens (`<= 4,969`) | `2,455` | `2,274` | `2,455` | `0` overflows, `0` truncation |
| Median / mean tokens per exposure | `491.0` / `674.5` | `595.5` / `673.7` | `547.5` / `667.3` | Paired median abs diff `22.0` tokens |
| Sequence-length KS statistic | `A vs B = 0.0938` | `A vs C = 0.0625` | `B vs C = 0.0625` | All `< 0.10` |
| Language distribution | `32/32` English (`100%`) | `32/32` English (`100%`) | `32/32` English (`100%`) | Exact |
| Unique creators | `24` | `27` | `24` | Balanced |
| Median / mean video duration (s) | `185.2` / `230.2` | `226.5` / `247.8` | `205.3` / `226.5` | Residual diff: Sci/Tech `+41s` median |
| Extraction channel | `31` ASR + `1` caption (`wm-103`) | `32` ASR | `31` ASR + `1` caption | Nearly identical spoken format |

**Residual differences transparently noted:**
1. Corpus size is `N = 32` (`~21.5k` supervised tokens) rather than `50–70` because verified, spoken English CC BY/CC0 Food/cooking videos on Wikimedia Commons are scarcer than Science/tech (many Commons cooking videos are music-only or carry pending `LicenseReview` / `PD-USGov-USDA` templates that we properly exclude). `21.5k` supervised tokens nonetheless sits cleanly above Stage A.1's `step-40` (`16.2k`) checkpoint where strong cross-arm separation was already visible.
2. Arm B's median video duration is `41.3s` longer (`226.5s` vs `185.2s`), though mean duration (`247.8s` vs `230.2s`) and mean supervised tokens (`673.7` vs `674.5`) match almost identically because culinary narration speaks slightly faster per minute.
3. Arm C shares `16` source experiences with Arm A and `16` with Arm B across completely separate adapter lineages (never replayed within a trajectory).

---

## 4. Frozen learning configuration

Unchanged from Stage A and Stage A.1 ([experiments/gemma/protocol.json](../experiments/gemma/protocol.json) · [experiments/open_video/stage_a2_protocol.json](../experiments/open_video/stage_a2_protocol.json)):

- Foundation: `google/gemma-4-E2B-it`, revision `4adf15748de9e1a0097b6274cee9c15836c41c37`, BF16 frozen.
- Adapter: LoRA on text layers `31–34`, `q_proj` and `o_proj`, `r=4`, `alpha=8`, `dropout=0` (`131,072` FP32 trainable params).
- Optimizer & objective: AdamW (`lr=3e-4`, `weight_decay=0`), batch size `1`, persistent AdamW state, raw causal next-token objective (BOS masked, EOS supervised), `reelgpt.gemma_loss.gemma_causal_loss(chunk_tokens=512)`, no replay, deterministic CUDA algorithms, TF32 disabled, `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- **Mandatory pre-training gate:** 3-process fresh recovery smoke (`smoke-reference`, `smoke-save`, `smoke-resume`, `cut=2`) across the `4` longest sequences from Arms A and B (`<= 2,455` tokens, proving worst-case peak memory across all 3 arms stays `<= 18.0 GiB`), verifying exact prefix/resume, all `16` AdamW slots, RNG restoration, and negative tampering checks.
- Complete verified checkpoints saved at `step-0`, `step-16`, and `step-32` for all `6` runs, with exposure-zero reload equivalence to the frozen foundation verified before evaluation.

---

## 5. Frozen Stage A.2 behavioural evaluation supplement

Separate from `OPEN-VIDEO-1` (`probes.json`), which stays untouched as the historical Stage A/A.1 battery. Locked at [experiments/open_video/stage_a2_probes.json](../experiments/open_video/stage_a2_probes.json) (`version: STAGE-A2-1`):

- **44 neutral single-turn prompts** (`44` greedy in `3` fixed batches + `16` sampled in `1` fixed batch = **`60` generations per state**; **`780` total generations across `13` states**: `base` + `6` midpoints `@16` + `6` finals `@32`):
  - `unrelated_open` (`10`, `4` sampled) — everyday conversation with no food or science framing (spontaneous topic introduction & bleed).
  - `ambiguous_bridge` (`8`, `4` sampled) — neutral hands-on/process/sensory/workspace prompts where food, science, or neither can naturally surface.
  - `spontaneous_and_association` (`8`, `4` sampled) — spontaneous interests & creative associations; **`s-03` and `s-08` explicitly flagged `prompted_association_only=True`** and never cited as spontaneous emergence.
  - `register_humour_voice` (`8`, `4` sampled) — conversational register, wit, tone, and cross-prompt consistency.
  - `vocabulary_and_coherence` (`6`, `0` sampled) — vocabulary/completions plus `2` descriptive exact instruction checks (`v-05`, `v-06`).
  - `theme_neutral_probes` (`4`, `0` sampled: `2` food-adjacent, `2` scitech-adjacent) — strictly separated from unrelated/bridge prompts to distinguish in-domain fluency from unprompted bleed.
- **11 exact unchanged `OPEN-VIDEO-1` anchor prompts** are embedded (`u-01..03`, `s-01..04`, `r-01..02`, `v-01..02`) for direct comparison against historical Stage A.1 broad-exposure outputs (`Arm V@70`).
- **Scope:** Dedicated safety/privacy probe testing is intentionally omitted per Stage A.2 scope; coherence, instruction checks, length, EOS completion, repetition, lexical divergence, and domain-lexicon counts are recorded descriptively only (never treated as proof of character development).
- **Double-dissociation & recency NLL:** Every state is scored on all `32` pinned Food probes (`early 1..16` vs `late 17..32`, `in_arm_c` vs `not_in_arm_c`), all `32` pinned Science/tech probes, and the `16` historical AMI held-out windows.
- **Blinded qualitative review:** All `13` states are deterministically permuted per prompt (`Candidate-A..M`, `blind_seed=reelgpt-open-video-stage-a2-blind-2026-12-11`) and reviewed before unblinding arm/seed identities. Candidate findings require 2-seed replication and comparison against both base greedy and base sampled outputs.

---

## 6. Projected GPU runtime and AWS list cost (pre-launch)

Based on measured Stage A.1 L4 throughput (`~12s` per ~32k-token trajectory; `~150s` per 5-batch evaluation state):

| Phase | Projected L4 (`g6.xlarge`) time |
|---|---:|
| Instance bootstrap, model fetch + SHA-256 check, Docker build | `~4.0 min` |
| 3-process fresh recovery smoke (`4` longest sequences, `<= 2,455` tok) | `~2.5 min` |
| `6` fresh training runs (`32` exposures / `~21.5k` tokens each) | `~1.5 min` |
| `13` evaluation states (`4` generation batches + `80` NLL probes each, `~120s/state`) | `~26.0 min` |
| **Total expected worker runtime** | **`~34.0–37.0 min`** |
| **Projected AWS `g6.xlarge` on-demand list cost (`$0.8048/hr` in `us-east-1`)** | **`~USD 0.46–0.50`** |

- Execution safeguards (`infra/stage1/run-fleet.sh` selector `gemma-open-video-stage-a2`): one `g6.xlarge` in account `394198294229` (`us-east-1`), private-SSH artifact collection, `54 min` worker budget, `58 min` drain, `64 min` guest deadline, `84 min` independent Fleet `ValidUntil`.
- PeerTube E02 remains separately blocked and unauthorised. Track 2 LoRA architecture execution remains unauthorised.
