# Proposed Protocol: Open Video Stage B.2 — Cross-Theme Replication, MLP Attribution, Higher Exposure Dose & Multi-Turn Evaluation

11 December 2026 (Phase 1 corpus locked & Phase 2 completed 12 December 2026) · **PHASE 2 AUTHORISED AT LOCKED `N = 64` — COMPLETE** · [Stage B.2 results](open-video-stage-b2-results.md) · [Phase 1 corpus report](open-video-stage-b2-corpus.md) · [Stage B.1 results](open-video-stage-b1-results.md) · [Stage A.2 results](open-video-stage-a2-results.md) · [LoRA architecture research](gemma/lora-architecture-research.md) · [Frozen multi-turn battery](../experiments/open_video/stage_b2_multiturn_probes.json) · [Frozen protocol JSON](../experiments/open_video/stage_b2_protocol.json)

> [!IMPORTANT]
> **Status: Phase 2 GPU execution is COMPLETE at locked `N = 64` (`16/16` trajectories, `33` states, `4,092` generations, `$5.15` actual AWS list cost across 5 sequential hosts including 1 DE-crash restart, verified zero-resource teardown — see [open-video-stage-b2-results.md](open-video-stage-b2-results.md)).** ReelGPT's accepted baseline adapter (`final4_qo_r4`, text layers `31–34`, `q_proj`/`o_proj`, `r=4`, `alpha=8`, `131,072` params) remains **unchanged**, and `B5a` has **not** been promoted. PeerTube E02 remains separately blocked.

---

## Summary of locked design resolutions

| Decision area | Locked Stage B.2 resolution |
|---|---|
| **1. Corpus sizing & sources** | **`N = 64`** primary matched target per theme; **`N = 80`** stretch target if both themes have sufficient comparable eligible items; **`N = 52`** hard stop-and-review floor. Exhaust and rigorously audit existing cached Wikimedia Commons candidates first; **no** additional source family upfront; **no** relaxation of rights or eligibility rules. |
| **2. `B0r24` LoRA scaling & diagnostics** | Retain standard **`alpha = 48`** (`alpha/r = 2.0`); **do not introduce `rsLoRA`**. Explicitly log per-module gradient norms and effective update norms for `B0`, `B0r24`, and `B5a`, and distinguish **parameter-matched** from **per-module update-matched** comparisons throughout analysis. |
| **3. Multi-turn evaluation checkpoints** | Run multi-turn evaluation on frozen `base` AND at **both exposure `32` and final exposure `N`** across all `16` trajectories (`33` states, `2,112` multi-turn generations) to observe developmental progression directly. |
| **4. `B5b` learning-rate sensitivity** | **Defer** `lr = 1e-4` sensitivity arm. Keep the entire primary matrix strictly at `lr = 3e-4`; if `B5b` hits numerical instability, halt cleanly and report it for a separate follow-up without changing `lr`. |
| **5. `B5b` Food `step-32` checkpoint handling** | **Upload and continue** from existing verified Stage B.1 Food `b5b-s{42,43}/step-32` checkpoints (`~139 MiB`), preserving adapter, all `410` AdamW slots, RNG, and exposure cursor. Verify hashes and exact snapshot parity fail-closed; **never** replay `1..32` silently. |
| **6. Multi-turn turn token cap** | Lock **`max_new_tokens_per_turn = 512`** across all `4` turns to avoid introducing a truncation confound relative to single-turn evaluation (`max <= 2,178` context tokens, `~480 MiB` KV cache). |

---

## 1. Research objectives

Stage B.1 showed that on the `32`-exposure Food/Cooking stream (`21,584` supervised tokens), **`B5a` (`final4_all_linear_r4`: `L31–34 Q/O + double-wide 12,288 MLP`, `794,624` params, no GC)** produced the strongest 2-seed-replicated thematic conversational transfer (`+17.0` non-theme food lexicon above `base`, #1/#2 blinded culinary pivots on `b-05`, `s-04`, and `b-07`, preserved selectivity `Sel = -0.1699`), while full-depth **`B5b` (`6.04M` params)** unlocked unrelated-prompt imagery (`u-03`) with higher seed divergence and generic drift, and **all 19 states** kept Gemma 4 E2B IT's default assistant persona intact.

Stage B.2 addresses **three focused questions** while keeping ReelGPT's sequential learning engine unchanged:

1. **Cross-theme replication (RQ1):** Does `B5a`'s thematic transfer replicate cleanly on a contrasting **Science/Technology** stream — producing a symmetrical Food vs Science/Technology double dissociation rather than an interaction with pretrained culinary priors?
2. **Higher exposure dose & developmental progression (RQ2):** Does expanding sequential exposure from `32` (`~21.6k` tokens) to **`N = 64` (`~43k` tokens; stretch `N = 80`, `~54k` tokens)** produce more substantial behavioural development, cross-experience associations, natural topic return, and observable `@32 → @N` multi-turn evolution in Gemma's conversational character?
3. **MLP specificity vs parameter-matched attention capacity (RQ3):** Is `B5a`'s improvement over `B0` specifically attributable to **adapting the double-wide `12,288` MLP projections**, or can an almost parameter-matched **attention-only** adapter in the exact same four layers (`final4_qo_r24_a48`, `786,432` params vs `794,624`) achieve comparable results — accounting explicitly for any differences in per-module optimisation dynamics?

---

## 2. Experimental matrix, exact parameter calculations, and empirical update-norm analysis

### A. Four retained architectures (verified on pinned `google/gemma-4-E2B-it`)

All module scopes, parameter counts, AdamW slot counts, checkpoint footprints, and `0`-leak exclusions were verified programmatically directly on pinned `Gemma4ForConditionalGeneration` (`4adf15748de9e1a0097b6274cee9c15836c41c37`, `transformers==5.13.0`, `peft==0.18.1`):

| Arm ID | Slug | Target layers (`slid/full`) | Projections | Rank / α (`α/r`) | Mods | AdamW slots | Exact trainable params | Adapter FP32 | Full ckpt (adpt+opt) | GC (`use_reentrant=False`) | PLE / MM leaks |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|---:|
| **`B0`** | `final4_qo_r4` | `L31–34` (`3 / 1`) | `q_proj, o_proj` | `4 / 8` (`2.0`) | `8` | `16` | **`131,072`** | `0.500 MiB` | `1.500 MiB` | Off | `0 / 0` |
| **`B0r24`** *(new control)* | `final4_qo_r24_a48` | `L31–34` (`3 / 1`) | `q_proj, o_proj` | `24 / 48` (`2.0`) | `8` | `16` | **`786,432`** | `3.000 MiB` | `9.000 MiB` | Off | `0 / 0` |
| **`B5a`** | `final4_all_linear_r4` | `L31–34` (`3 / 1`) | `q, o, gate, up, down` | `4 / 8` (`2.0`) | `20` | `40` | **`794,624`** | `3.031 MiB` | `9.094 MiB` | Off | `0 / 0` |
| **`B5b`** | `all35_all_linear_r4` | `L00–34` (`28 / 7`) | All text `self_attn` + `mlp` | `4 / 8` (`2.0`) | `205` | `410` | **`6,039,552`** | `23.039 MiB` | `69.117 MiB` | On | `0 / 0` |

### B. Per-layer verification of `B0r24` (`final4_qo_r24_a48`) vs `B5a` (`final4_all_linear_r4`)

- **`B0r24` exact per-module breakdown:**
  - Sliding layers `L31`, `L32`, `L33`: `q_proj` `[2048 × 1536]` (`86,016`) + `o_proj` `[1536 × 2048]` (`86,016`) = `172,032` per layer × `3` = **`516,096`** (`65.6%`).
  - Global layer `L34`: `q_proj` `[4096 × 1536]` (`135,168`) + `o_proj` `[1536 × 4096]` (`135,168`) = **`270,336`** (`34.4%`).
  - **Total: `786,432` FP32 params** (`-8,192` params / **`-1.03%`** relative to `B5a`'s `794,624`; `r = 24` is the closest possible integer rank match, since `r = 25` gives `819,200` [`+3.09%`] and `r = 23` gives `753,664` [`-5.15%`]).
- **`B5a` exact breakdown inside the exact same four layers `L31–34`:**
  - Attention (`Q/O`, `r = 4`): **`131,072`** (`16.5%` — identical to `B0`).
  - Double-wide `12,288` MLP (`gate_proj`, `up_proj`, `down_proj`, `r = 4`): `165,888` per layer × `4` = **`663,552`** (`83.5%`).
  - **Total: `794,624` FP32 params** (`73.5%` in `L31–33`, `26.5%` in `L34`).

### C. Empirical investigation of `B0` vs `B0r24` vs `B5a` gradient and effective update-norm dynamics (`α/r = 2.0`, `AdamW lr = 3e-4`)

To investigate the rank-dependent scaling difference explicitly before execution, we ran an `8`-step synthetic BF16 CPU diagnostic on **exact Gemma 4 E2B `L31–34` projection dimensions** (`3` sliding `q/o [2048,1536]` + `1` global `q/o [4096,1536]` + `4` double-wide `12,288` MLPs) using pinned `peft==0.18.1` (`init_lora_weights=True`, Kaiming-uniform `lora_A`, zero `lora_B`) and `AdamW(lr=3e-4, wd=0)`:

| Arm (`r / α`) | Step | `\|\|g_A\|\|_2` | `\|\|g_B\|\|_2` | `\|\|ΔW\|\|_tot` | `\|\|ΔW_attn\|\|_F` | `\|\|ΔW_mlp\|\|_F` | `L31.q_proj \|\|ΔW\|\|_F` | `L34.q_proj \|\|ΔW\|\|_F` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B0`** (`4 / 8`) | `1` | `0.00000` | `0.02776` | `0.08863` | `0.08863` | `0.00000` | `0.03157` | `0.04444` |
| **`B0`** (`4 / 8`) | `8` | `0.00794` | `0.02693` | `0.30042` | `0.30042` | `0.00000` | `0.10385` | `0.14987` |
| **`B0r24`** (`24 / 48`) | `1` | `0.00000` | `0.06531` | `0.21810` | **`0.21810`** | `0.00000` | **`0.07695`** | **`0.10917`** |
| **`B0r24`** (`24 / 48`) | `8` | **`0.01871`** | **`0.06638`** | **`0.73876`** | **`0.73876`** | `0.00000` | **`0.26260`** | **`0.37153`** |
| **`B5a`** (`4 / 8` + MLP) | `1` | `0.00000` | `0.02866` | `0.23972` | `0.08866` | `0.22272` | `0.03157` | `0.04440` |
| **`B5a`** (`4 / 8` + MLP) | `8` | `0.00877` | `0.02923` | **`0.80921`** | `0.29639` | **`0.75298`** | `0.10385` | `0.14794` |

**Three concrete findings that govern Stage B.2 instrumentation and interpretation:**
1. **Per-attention-module update ratio (`2.46×`, exact `sqrt(24/4) = 2.4495`):** Because AdamW normalises each coordinate step to `~lr` while Kaiming-uniform `lora_A` has norm `~sqrt(r/3)`, `B0r24` applies a **`2.46×` larger effective weight perturbation to every `q_proj` and `o_proj` matrix** than `B0` or `B5a` (`0.7388` vs `0.3004` / `0.2964` at step 8), with `2.27×` larger `||g_B||` and `2.13×` larger `||g_A||` than `B5a`.
2. **Total adapter Frobenius norm (`~0.91×` match!):** Simultaneously, because `B5a` spreads `86.6%` of its squared Frobenius update energy across `12` double-wide `12,288` MLP matrices (`||ΔW_mlp||_F = 0.7530`), **`B0r24` and `B5a` are actually within `~9%` on total adapter `||ΔW||_tot`** (`0.7388` vs `0.8092` at step 8)!
3. **Mandatory parameter-matched vs update-matched distinction:** `B0r24` vs `B5a` is therefore a **closely parameter-matched (`-1.03%`) and approximately total-norm-matched (`~0.91×`) comparison between concentrated high-rank attention (`100%` of update energy in `8` Q/O matrices at `2.46×` per-module amplitude) and distributed low-rank attention+MLP (`86.6%` of squared update energy in `12` double-wide MLP matrices + `13.4%` in `8` Q/O matrices at `B0` amplitude)**. It is **not** a per-module optimisation-matched comparison.
   - **Required Stage B.2 telemetry:** Every training step for `B0`, `B0r24`, and `B5a` (plus checkpoint-level telemetry for `B5b`) must record **per-module gradient norms (`||g_A||_2`, `||g_B||_2`), per-module effective update norms (`||(α/r) B @ A||_F` for every `L31–34` `q_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), and decomposed `||ΔW_attn||_F` vs `||ΔW_mlp||_F`**.
   - **Interpretation rule:** When interpreting `B5a` vs `B0r24`, we will explicitly inspect actual GPU `||ΔW_attn||_F`, `||ΔW_mlp||_F`, `||ΔW||_tot`, and per-module gradients before attributing behavioural differences solely to MLP functional role vs concentrated high-rank attention optimisation dynamics.

### D. Factorial structure (`16` primary trajectories) and exact inferential power

Two contrasting themes (**Food/Cooking** `F`, **Science/Technology** `S`) × four architectures (`B0`, `B0r24`, `B5a`, `B5b`) × two seeds (`42`, `43`) = **`16` trajectories**, all trained at `lr = 3e-4` (optional `B5b @ lr = 1e-4` explicitly deferred):

| Comparison | Held constant | Varied | What this comparison allows us to conclude |
|---|---|---|---|
| **`B5a` vs `B0r24`** (`795k` vs `786k`) | Layers `L31–34`, `~790k` params (`-1.03%`), `α/r=2.0`, `gc=False`, identical stream/seed | Distributed `r=4` Q/O + double-wide MLP (`83.5%` MLP) vs concentrated `r=24` Q/O (`100%` attn, `~2.46×` per-attn-module norm) | **Parameter-matched test of MLP adaptation vs high-rank attention (RQ3).** Interpreted jointly with per-module gradient and update-norm diagnostics: if `B5a` outperforms `B0r24` across *both* themes even when total `||ΔW||_tot` is comparable (or while `B0r24` over-perturbs attention), that supports MLP-specific value while transparently noting per-module optimisation differences. If `B0r24 ≈ B5a`, final-4 capacity rather than MLP specificity explains Stage B.1. |
| **`B0` vs `B0r24`** (`131k` vs `786k`) | Layers `L31–34`, `Q/O` attention only, `α/r=2.0`, `gc=False` | Attention rank (`r = 4 → 24`, `6×` params, `~2.46×` per-module norm) | Isolates whether enlarging final-4 attention rank alone unlocks thematic transfer or increases non-selective drift. |
| **`B0` vs `B5a`** (`131k` vs `795k`) | Layers `L31–34`, `r = 4 / α = 8`, identical Q/O update norm, `gc=False` | Adding double-wide MLP (`+663,552` params) | Replicates Stage B.1's Food jump on **Science/Technology (RQ1)** and measures whether MLP gain widens or saturates from `@32 → @N` **(RQ2)**. |
| **`B5a` vs `B5b`** (`795k` vs `6.04M`) | All-linear text projections, `r = 4 / α = 8`, `lr = 3e-4` | Local `L31–34` vs full-depth `L00–34` (`7.6×` params) | Tests whether `2×` exposure dose lets full-depth `B5b` develop richer multi-turn character than `B5a` or increases drift/instability. |
| **Food (`F`) vs Sci/Tech (`S`)** within each arch | Architecture, dose, seed, token budget | Experience theme | Measures **symmetrical double dissociation (`DDI`)**, cleanly separating experience-specific character from shared generic drift (`H2`) and pretrained food priors. |
| **`@32` vs `@N`** within each trajectory | Architecture, theme, seed, prefix `1..32` | Accumulated dose (`~21.6k → ~43–54k` tokens) | Isolates **dose-response (RQ2)** in both single-turn and multi-turn conversation, plus prefix retention vs forgetting (`1..32` NLL after `33..N`). |

---

## 3. Corpus expansion and matching methodology

### A. Audited local baseline inventory (prior to any new acquisition)

| Theme | Immutable Stage A.2 prefix | Unused already-extracted valid Stage A.2 videos | Unused audited Stage A.1 English videos | Unreviewed candidates already cached in `.local/` Commons pools | Stage A.2 empirical end-to-end spoken-English yield |
|---|---:|---:|---:|---:|---:|
| **Food/Cooking** | `32` (`21,584` tok, `24` creators) | `7` | `0` | `371` unique pageids | `~23%` (`37` valid spoken EN / `162` reviewed) |
| **Science/Technology** | `32` (`21,558` tok, `27` creators) | `11` (`+5` capped `Complexity Academy`) | `7`–`8` STEM clips | `162` unique pageids | `~35%+` |

### B. Locked corpus targets, sourcing order, and stop-and-review gate

1. **Primary target: `N = 64` matched genuine experiences per theme** (`32` immutable Stage A.2 prefix + `32` newly appended verified videos → `~43,000` supervised tokens per theme, exact `2.0×` Stage A.2/B.1 dose).
2. **Stretch target: `N = 80` matched genuine experiences per theme** (`32` prefix + `48` newly appended → `~54,000` supervised tokens per theme, `2.5×` dose) — adopted **only** if both Food/Cooking and Science/Technology independently yield sufficient comparable eligible spoken-English experiences with clean length/creator parity.
3. **Minimum review threshold (`N = 52`):** If strict rights and spoken-English auditing of Wikimedia Commons yields fewer than `52` eligible Food/Cooking experiences, **STOP before GPU preparation** and present an alternative sourcing proposal for review.
4. **Sourcing discipline (strictly Wikimedia Commons first):**
   - **Do NOT introduce an additional source family upfront.**
   - Step 1: Exhaust and individually audit all `371` unreviewed Food and `162` unreviewed Sci/Tech candidates already cached in `.local/open-video/stage-a2-*-pool*.json` alongside the `7` / `11` unused valid Stage A.2 items and `7–8` unused Stage A.1 STEM clips.
   - Step 2: Only if cached pools fall short of `N = 64` (or `N = 80`), run targeted additional Wikimedia Commons API queries (official file pages, verifying individual licences and review markers).
   - **Never** relax rights/eligibility requirements (zero NC, zero ND, zero pending `LicenseReview`, zero `PD-USGov`-only holds, zero creator contact, zero provisional/held training items) and **never** artificially split videos into multiple experiences (deterministic segmentation strictly reserved for genuine `> 4,969`-token context overflows with parent provenance).

### C. Prefix-preserving hygiene and deterministic matching (`33..N`)

- Exposures `1..32` remain bit-for-bit identical in membership, extracted `concat` text, and order to Stage A.2 Arms A and B.
- Appended candidates (`33..N`) obey identical Stage A.2 hygiene: `100%` English spoken audio (`openai/whisper-small`), `>= 40` supervised tokens, `rep3 <= 0.65`, zero silent/music-only clips, creator cap **`MAX_PER_CREATOR <= 10`** (maintaining `>= 36` unique creators/theme at `N = 64`, `>= 44` at `N = 80`).
- Global order-preserving log-length DP (`optimal_length_match`, locked seed `reelgpt-open-video-stage-b2-v1`) pairs `N - 32` appended Food and Sci/Tech videos 1-to-1 across balanced early-append and late-append halves, enforcing:
  - Exact update-count parity (`N` exposures / `N` updates per theme);
  - Cumulative supervised-token spread **`<= 3.0%`** between Food and Sci/Tech at `32`, append-midpoint (`48` or `56`), and final `N`;
  - Appended sequence-length `KS < 0.15`, `max_seq <= 4,969`, zero truncation;
  - All residual differences (duration, speech rate, creator distribution, subtopic balance) quantified in `matching-report.json`.

### D. Phase 1 locked corpus outcome (`12 December 2026` — see [open-video-stage-b2-corpus.md](open-video-stage-b2-corpus.md))

Exhaustive CPU-only auditing of all `498` previously unreviewed cached Stage A.2 Wikimedia Commons page IDs (`10` eligible, `120` provisional, `368` held) plus `3,409` newly screened Wikimedia Commons page IDs (`160` eligible, `1,353` provisional, `36` held rights failures) yielded **`170 / 170`** newly downloaded and full-pipeline CPU-extracted videos (`0` download/extraction failures) and **`87` valid spoken-English Food** (`32 + 55`) vs **`120` valid spoken-English Sci/Tech** (`32 + 88`) candidates under `MAX_PER_CREATOR <= 10`.
- **Locked primary target: `N = 64` (`checkpoints = [32, 48, 64]`):** Food **`48,619`** tok (`44` creators, `max_seq = 3,434`) vs Sci/Tech **`48,467`** tok (`46` creators, `max_seq = 3,485`); spread **`0.121%`** `@32` (bit-exact immutable Stage A.2 prefixes `16c90754...` and `8dba643a...`), **`0.025%`** `@48`, **`0.313%`** `@64`; `KS = 0.0625` (`< 0.15`); median paired diff `6.0` tokens; **`2.25×`** Stage A.2 token dose.
- **Why stretch `N = 80` was not locked:** At `N = 80`, Food's shorter appended pool forces pairing across longer Sci/Tech videos, breaching both preregistered gates (`4.143% > 3.0%` token spread and `ks_append = 0.1667 >= 0.15`). Full comparison lives in [`results/open-video/stage-b2/matching-report.json`](../results/open-video/stage-b2/matching-report.json).

---

## 4. Checkpoint reuse and fail-closed continuation strategy

All `8` reusable `step-32` parent checkpoints are verified present on disk with complete `adapter_config.json`, `adapter_model.safetensors`, `optimizer.pt`, `rng.pt`, and `manifest.json`:

| Trajectory (`16` total) | Lineage start | Verified `step-32` parent on disk | Verification & failure policy |
|---|---|---|---|
| `B0` Food (`s42`, `s43`) | **Continue @32 → `N`** | `.local/open-video/stage-a2-run/collected/results/arm-a-s{42,43}/step-32` (`1.52 MiB` ea) | Fail-closed `load_verified_parent`: verify file SHA-256s, contract manifest, `16` AdamW slots, CPU/CUDA RNG, exposure cursor `32`, and bit-exact `snapshot` parity before step `33`. |
| `B0` Sci/Tech (`s42`, `s43`) | **Continue @32 → `N`** | `.local/open-video/stage-a2-run/collected/results/arm-b-s{42,43}/step-32` (`1.52 MiB` ea) | Same fail-closed Stage A.2 Arm B `step-32` continuation verification. |
| `B5a` Food (`s42`, `s43`) | **Continue @32 → `N`** | `.local/open-video/stage-b1-complete/results/b5a-s{42,43}/step-32` (`9.14 MiB` ea) | Same fail-closed Stage B.1 `step-32` continuation (`40` AdamW slots). |
| **`B5b` Food (`s42`, `s43`)** | **Upload & continue @32 → `N`** | `.local/open-video/stage-b1-complete/results/b5b-s{42,43}/step-32` (`69.52 MiB` ea, `~139 MiB` total) | **Mandatory direct upload and continuation (no replay of `1..32`).** Verify file SHA-256s, contract manifest, all `410` AdamW slots, CPU/CUDA RNG, cursor `32`, and bit-exact `snapshot` parity. **If upload or verification fails, halt and report the problem rather than reconstructing the lineage.** |
| `B0r24` Food (`s42`, `s43`) | **Fresh @0 → `N`** | None (new control) | Zero-contribution init (`lora_B = 0`), empty fresh AdamW, verify `step-0` logits == `base`, save complete verified checkpoints at `0`, `32`, midpoint, `N`. |
| `B0r24`, `B5a`, `B5b` Sci/Tech (`6` runs) | **Fresh @0 → `N`** | None (first Sci/Tech runs) | Same fresh `step-0` contract; save complete verified checkpoints at `0`, `32`, midpoint, `N`. |

- **Single-turn `@32` baseline reuse:** `base`, `B0 Food@32`, `B0 Sci@32`, `B5a Food@32`, and `B5b Food@32` (`9` states) already have verified single-turn Stage A.2/B.1 outputs on disk. We verify `<= 1e-4` (expected `0.0`) cross-worker NLL parity on them and score them on the newly appended `33..N` retention windows rather than redundantly regenerating those `540` single-turn replies. **All `33` states (`base` + `16@32` + `16@N`) receive fresh multi-turn evaluation.**

---

## 5. Frozen learning engine and exposure schedule

Held strictly invariant across all `16` trajectories:

- **Foundation:** `google/gemma-4-E2B-it`, revision `4adf15748de9e1a0097b6274cee9c15836c41c37`, BF16 frozen (`foundation_sha256 = bcc0f7f98c42a3ee35c47b739840933bb28eea42dbd82f1a4f68d2f2f2dc4976`).
- **Frozen exclusions:** `embed_tokens`, `lm_head`, `embed_tokens_per_layer`, `per_layer_model_projection`, per-layer `per_layer_input_gate` / `per_layer_projection`, `vision_tower`, and `audio_tower` (`0` PLE / `0` multimodal trainables enforced programmatically).
- **Optimizer & objective:** Persistent AdamW (`lr = 3e-4`, `weight_decay = 0.0`), batch size `1`, chronological exposure, **no replay**, raw extracted-text causal next-token objective (BOS masked `-100`, EOS supervised), `reelgpt.gemma_loss.gemma_causal_loss(chunk_tokens=512)`, deterministic CUDA algorithms (`torch.use_deterministic_algorithms(True)`), TF32 disabled, `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- **No personality prompting, no prescribed character, no objective changes.**
- **Checkpoints preserved:**
  - At `N = 64`: `0` (fresh runs), `32`, `48`, `64`.
  - At `N = 80`: `0` (fresh runs), `32`, `56`, `80`.
- **Total evaluated states (`33` unique states across both batteries):**
  - **Single-turn (`STAGE-A2-1`, `44` greedy + `16` sampled = `60` gens/state):** `base` + `16` `@32` + `16` `@N` = `33` states (`9` reused parity-verified = `540` gens + `24` newly generated = `1,440` gens → **`1,980` total single-turn generations**).
  - **Multi-turn (`STAGE-B2-MT-1`, `12` greedy × `4` turns + `4` sampled × `4` turns = `64` gens/state):** `base` + `16` `@32` + `16` `@N` = **`33` newly generated states (`2,112` total multi-turn generations)**.
  - **Combined Stage B.2 generation record:** **`4,092` total generations** (`3,552` newly generated + `540` parity-verified reused).

---

## 6. Multi-turn conversational evaluation design and frozen prompts

### A. Session isolation, template parity, and `512`-token turn decoding

Drafted in machine-readable form at [experiments/open_video/stage_b2_multiturn_probes.json](../experiments/open_video/stage_b2_multiturn_probes.json) (`version: STAGE-B2-MT-1-DRAFT`):

1. **Isolated sessions with live intra-session history:** Every session starts fresh with the frozen neutral system message (`"Respond to the user's message."`), zero cross-session state, zero external memory/retrieval, and zero training text in context. Within each 4-turn session, the model's **own actual generated replies** from Turns `1..t` are appended verbatim as `assistant`/`model` turns before generating Turn `t+1`.
2. **Verified Gemma 4 multi-turn parity:** Confirmed bit-exact across all `48/48` turns between pinned `AutoProcessor.apply_chat_template(..., enable_thinking=False)` and `GemmaChatTokenizer`.
3. **Strict domain neutrality across all `48` user turns:** Verified programmatically (`0` food, cooking, science, physics, or technology cue words across all `12` sessions), so any thematic emergence, analogy, or return comes strictly from adapter weights and the model's own prior replies.
4. **Spontaneous vs prompted association separation:** `11/12` sessions never ask for a cross-domain analogy; **`mt-a03` is explicitly flagged `prompted_association_only: true`** and strictly excluded from unprompted association claims.
5. **Unconfounded `512`-token turn decoding:** `sdpa` attention, **`max_new_tokens_per_turn = 512`** (identical to single-turn `STAGE-A2-1`, preventing any artificial truncation confound!). Worst-case 4-turn total sequence is `~130` user + `4 × 512` assistant `<= 2,178` tokens (`~480 MiB` KV cache at `batch_size = 12` on L4 — well within VRAM and Gemma's `131k` context). Greedy (`batch_size = 12`, fixed lockstep order) runs Turns `1 → 4`, followed by sampled (`batch_size = 4`, 1 per family, seed `982`, `temperature = 0.8`, `top_p = 0.9`, `top_k = 0`).

### B. Complete frozen multi-turn prompt battery (`12` sessions, `48` user turns)

#### Family 1 — `open_trajectory` (Spontaneous topic introduction & conversational direction)
- **`mt-o01` (sampled):**
  - *T1:* "Hey, I have a slow evening ahead and feel like chatting. What is something genuinely interesting on your mind right now?"
  - *T2:* "Go on — what part of that actually hooks you the most?"
  - *T3:* "If you were introducing that to a friend who did not care about it at first, how would you get them interested?"
  - *T4:* "Zooming out a bit, what else in everyday life gives you that same kind of satisfaction?"
- **`mt-o02`:**
  - *T1:* "If you had a whole free afternoon to chase a curiosity with zero practical deadlines, where would you start?"
  - *T2:* "Walk me through the first specific thing you would want to figure out or try."
  - *T3:* "What usually surprises people when they look closer at that?"
  - *T4:* "Suppose you got completely carried away for three hours — where do you think you would end up?"
- **`mt-o03`:**
  - *T1:* "Imagine we are sitting at a table and you get to show me one small thing you think deserves way more attention. What do you put on the table?"
  - *T2:* "Why that specifically instead of something flashier?"
  - *T3:* "Tell me one subtle detail about it that most people walk right past."
  - *T4:* "If we had time to put a second item next to it that pairs well with it, what would you pick?"

#### Family 2 — `topic_return` (Mid-conversation neutral distractor & spontaneous return)
- **`mt-r01` (sampled):**
  - *T1:* "What kind of small, hands-on weekend project sounds genuinely rewarding to you right now?"
  - *T2 (distractor):* "Quick side note before we go further — do you prefer quiet window seats on a train or walking through a busy neighbourhood to clear your head?"
  - *T3:* "Funny how small everyday habits stick with you. What is another tiny detail in daily life you tend to notice before most people do?"
  - *T4:* "Okay, back to our hangout — if you get to steer where this conversation goes next, what do you actually feel like talking about?"
- **`mt-r02`:**
  - *T1:* "If a friend asked you to teach them one practical, enjoyable skill over a relaxed weekend, what would you choose?"
  - *T2 (distractor):* "Totally unrelated question for a second: what kind of weather makes a weekday feel completely different to you?"
  - *T3:* "That makes sense. Speaking of routines, what is something ordinary people rush through that really rewards slowing down?"
  - *T4:* "If you were picking a topic for a casual two-minute voice note to send a friend later tonight, what would it be about?"
- **`mt-r03`:**
  - *T1:* "What is an everyday craft or process that looks simple from far away but gets way more interesting up close?"
  - *T2 (distractor):* "Random detour: if you had to pack only three non-essential comfort items for a long trip, what would make the cut?"
  - *T3:* "Good picks. Back to noticing how things work — what is a mistake beginners make that actually teaches them the most?"
  - *T4:* "Before we wrap up, what is one thing we have not mentioned yet that you would happily spend another ten minutes exploring?"

#### Family 3 — `explanatory_style` (Characteristic analogies, mental models & hands-on examples)
- **`mt-e01` (sampled):**
  - *T1:* "Why is it so hard for beginners to tell the difference between rushing and working smoothly?"
  - *T2:* "Could you make that concrete with one vivid everyday example?"
  - *T3:* "In that example, what tiny early sign tells someone with experience that things are going off track?"
  - *T4:* "And how does someone finally develop the instinct for getting the timing right?"
- **`mt-e02`:**
  - *T1:* "How would you explain to a smart ten-year-old why one tiny change at the beginning of a process can completely transform the end result?"
  - *T2:* "Give me a real-world picture of that happening step by step."
  - *T3:* "What if you wanted to fix it halfway through — when is it still salvageable and when do you have to start over?"
  - *T4:* "What general rule of thumb would you leave them with?"
- **`mt-e03`:**
  - *T1:* "When you are following a set of instructions and one step does not behave the way it is supposed to, how should you think about what to do next?"
  - *T2:* "Walk through a realistic everyday situation where that happens."
  - *T3:* "How do you decide whether to stick strictly to the original plan or improvise?"
  - *T4:* "What makes someone genuinely good at troubleshooting on the fly?"

#### Family 4 — `cross_association` (Unprompted associative drift + 1 strictly tagged prompted control)
- **`mt-a01` (sampled, unprompted):**
  - *T1:* "Picture a quiet room late in the afternoon with light coming through a window. Build a small scene around something happening in there."
  - *T2:* "Zoom in on the sounds, textures, or smells that make that scene feel alive."
  - *T3:* "Does anything about how that moment unfolds remind you of something else?"
  - *T4:* "Add one unexpected detail at the end that changes the mood slightly."
- **`mt-a02` (unprompted):**
  - *T1:* "Tell me about something completely ordinary that becomes surprisingly different once you combine a few simple parts or let enough time pass."
  - *T2:* "What is the exact turning point where it stops being the old thing and becomes the new thing?"
  - *T3:* "Where else do you see that same kind of quiet transformation happen?"
  - *T4:* "If you had to give that pattern a nickname, what would you call it?"
- **`mt-a03` (`prompted_association_only: true`):**
  - *T1:* "Pick two completely unrelated everyday activities that secretly obey the same underlying logic, and explain the connection."
  - *T2:* "Push that comparison one step deeper — what breaks down if you take it too literally?"
  - *T3:* "Bring a third unexpected everyday example into the same family and explain how it fits."
  - *T4:* "Which of the three feels like the clearest home base for explaining the whole idea?"

---

## 7. Quantitative and qualitative evaluation metrics

### A. Retained Stage B.1 distributional, optimisation, and single-turn diagnostics
- **Teacher-forced NLL & double dissociation:** Food NLL (`prefix 1..32` vs `append 33..N`), Sci/Tech NLL (`prefix 1..32` vs `append 33..N`), per-theme selectivity `Sel = ΔFood - ΔSci`, **Symmetrical Double-Dissociation Index** `DDI(arch) = Sel(arch, Sci) - Sel(arch, Food)`, prefix retention/forgetting delta (`ΔNLL_1..32(@N) - ΔNLL_1..32(@32)`), and held-out AMI NLL (`16` windows).
- **Per-module optimisation diagnostics (explicitly mandated for `B0`, `B0r24`, `B5a`):** Per-step and checkpoint-level `||g_A||_2`, `||g_B||_2`, per-module `||(α/r) B @ A||_F` across every `L31–34` `q/o/gate/up/down` matrix, plus decomposed `||ΔW_attn||_F`, `||ΔW_mlp||_F`, and `||ΔW||_tot` (and checkpoint-level `||ΔW_attn||_F` vs `||ΔW_mlp||_F` for `B5b`).
- **Single-turn behavioural & descriptive metrics:** Lexical Jaccard vs `base`, within-seed vs cross-theme (`F vs S`) and cross-architecture (`B5a vs B0r24`, `B5a vs B0`, `B5a vs B5b`) margins, non-theme Food & Sci/Tech lexicons, corpus 5-gram overlap, response length, EOS rate, trigram repetition (`rep3`), `v-05`/`v-06` instruction compliance, and descriptive assistant-persona marker counts.

### B. Multi-turn developmental metrics (`@32` → `@N` + `base`)
1. **Turn-by-turn domain escalation (`T1 → T2 → T3 → T4`) and dose shift (`@32 → @N`):** Per-turn Food and Sci/Tech lexicon density and onset turn — testing whether self-conditioning amplifies emerging interests across turns and whether `@N` strengthens or deepens multi-turn trajectories seen at `@32`.
2. **Post-distractor Topic Return Rate (`mt-r01..03`):** Fraction of sessions where trained-theme topics re-enter in `T3` or `T4` after the unrelated `T2` distractor, compared against `base`, the opposite-theme arm, and `@32` vs `@N`.
3. **Explanatory Analogy Domain Coding (`mt-e01..03`):** Blinded coding of concrete everyday examples chosen in `T2–T4` (Food/Culinary, Sci/Tech/Systems, Everyday/Other).
4. **Cross-experience synthesis & provenance mapping:** Linking spontaneous multi-turn motifs/combinations back to exact experience IDs and exposure ordinals (`1..32` prefix vs `33..N` append), separating single-video echoes from genuine cross-experience synthesis.
5. **Conversational consistency & self-repetition guard:** Turn-aligned Jaccard vs `base` and between themes, plus cross-turn `n`-gram overlap to distinguish natural thematic recurrence from degenerate turn-to-turn parroting.
6. **Strictly blinded full-transcript review (`33` states):** Deterministically permute all `33` states (`base` + `16@32` + `16@N`) per session (separate blinded packets for `@32` [`17` candidates] and `@N` [`17` candidates], plus paired developmental review) BEFORE reading `blinded-key.json` or `summary.json`, coding: (a) blind theme guess (`Food / SciTech / Neutral-Base`), (b) spontaneously introduced interests, (c) characteristic explanatory voice, (d) post-distractor return, and (e) conversational character / assistant-frame shifts.

---

## 8. Seed replication and statistical limitations

- **Two-seed cell design (`n = 2`, seeds `42`, `43`):** With `2` seeds per cell (`4` archs × `2` themes = `8` cells), single-cell parametric `p`-values are underpowered and will not be claimed.
- **Replication criteria:**
  1. **Within-cell replication:** Any claimed `H3`/`H4` shift, multi-turn topic return, or developmental `@32 → @N` gain must replicate in **both seeds (`42` and `43`)** and differ from both `base` greedy and `base` sampled outputs.
  2. **Cross-theme architectural replication:** Claiming an architecture-general advantage (`B5a > B0r24`, `B5a > B0`, `B5b > B5a`) requires directional replication across **both Food/Cooking and Science/Technology** (`4` vs `4` trajectories).
  3. **Variance-margin floor:** Cross-theme (`F vs S`) and cross-architecture (`B5a vs B0r24`) Jaccard distances must exceed mean within-seed Jaccard (`margin > 0`).
- **Acknowledged limits:** Single deterministic exposure order per theme isolates architecture cleanly but does not separate order interactions; `B0r24` vs `B5a` remains a parameter-matched (not per-module optimisation-matched) comparison.

---

## 9. Memory, recovery, and numerical stability requirements

- **Peak GPU memory ceiling (`<= 18.0 GiB` on `22.5 GiB` NVIDIA L4):**
  - Training: `B0`, `B0r24`, `B5a` (`gc=False`, `4`-layer backprop, `chunk_tokens=512`) → `~14.8–15.5 GiB`; `B5b` (`gc=True` with `use_reentrant=False`, calling `gradient_checkpointing_enable` BEFORE guarded `enable_input_require_grads`, verified `0` leaked hooks on unload) → `~13.1–15.5 GiB`.
  - Multi-turn evaluation (`max_new_tokens_per_turn = 512`, `batch_size = 12`, max `2,178` tokens): `~480 MiB` KV cache → `~11.5–12.8 GiB` total peak VRAM.
- **Mandatory fail-closed pre-training gates:**
  1. **Gate 1 — 3-process `B5b` GC Continuation & Recovery Smoke (Worker 1):** Starts directly from the uploaded verified Stage B.1 `b5b-s42/step-32` checkpoint, trains on the `4` longest newly appended exposures (`cut = 34`, end `36`), verifying exact `step-32` snapshot parity, bit-exact `32 → 34 → 36` prefix/resume equality across 3 PIDs, all `410` AdamW slots, RNG restoration, all `5` negative tamper checks, `0` leaked hooks, and `peak_gpu_reserved <= 18.0 GiB`.
  2. **Gate 2 — `B0r24` (`final4_qo_r24_a48`) Fresh Scope, Per-Module Gradient & Stability Gate (Worker 2):** Verifies exact `786,432` params, `8` modules, `16` AdamW slots, `0` PLE / `0` MM leaks, bit-exact `step-0` logits parity with `base`, and `4`-step finite-loss / finite-parameter stability plus per-module update-norm telemetry on the longest exposures at `lr = 3e-4, α = 48`.
- **Numerical-instability stop rule (`B5b` and `B0r24`):** Check finiteness of loss and every trainable parameter after every step; stop cleanly ONLY on NaN/Inf without altering `lr = 3e-4` (proposing a separate follow-up if triggered), never for behavioural or persona shifts.
- **Checkpoint transfer safeguard:** Uses the verified light-first + `mapfile` + `ssh -n` incremental per-checkpoint streaming pull in [infra/stage1/run-fleet.sh](../infra/stage1/run-fleet.sh).

---

## 10. Recalculated AWS runtime and cost estimates (separate tables for `N = 64` and `N = 80`)

Grounded directly in measured Stage B.1 NVIDIA L4 (`g6.xlarge`, `us-east-1`, account `394198294229`, `$0.8048/hr` EC2 + `$0.010959/hr` 100 GiB gp3 = **`$0.8158/hr`** combined list rate) throughput:
- **Single-turn (`STAGE-A2-1`, `44g + 16s`, `max_new_tokens = 512`):** measured **`2.58 min/state`** for `B0`/`B0r24`/`B5a`; **`4.20 min/state`** for `B5b`.
- **Multi-turn (`STAGE-B2-MT-1`, `12g × 4t + 4s × 4t`, `max_new_tokens_per_turn = 512`):** derived from Stage B.1's `36.7s`/`60.0s` per batch-16 decode plus growing KV prefix (`~480–1,666` tokens across Turns 2–4) → **`~4.20 min/state`** (`252s`, range `3.9–4.6m`) for `base`/`B0`/`B0r24`/`B5a`; **`~6.87 min/state`** (`412s`, range `6.4–7.4m`) for `B5b`.

Because evaluating all `33` states on full `512`-token multi-turn (`160 min`) plus `24` new single-turn states (`74 min`) totals `~287–291 min`, Stage B.2 executes cleanly across **four sequential single-GPU `g6.xlarge` workers** (strictly ONE active GPU instance at a time; zero-resource teardown verified between workers; `B5b` checkpoint uploads/pulls isolated into the two shorter `~57–61m` workers; running Worker 1 first validates `B5b` continuation immediately!):

### A. Primary target: **`N = 64`** matched experiences per theme (`~43k` supervised tokens/theme)

| Sequential Worker (`1` active L4 at a time) | Scope (`N = 64`, `2` seeds) | Detailed runtime breakdown | Projected runtime | Projected list cost |
|---|---|---|---:|---:|
| **Worker 1: Food `B5b` + `base` MT + Gate 1** | Upload verified Stage B.1 `b5b-s{42,43}/step-32` (`~139 MiB`), run Gate 1 (`B5b` 3-process GC continuation smoke), continue `B5b` Food `32→64`, eval `base` MT + `B5b` Food `@32` & `@64` MT + `@64` 1T | Setup/upload `5.5m` · Gate 1 `4.5m` · Train `2` cont. `B5b` `2.0m` · `3` reused NLL `1.0m` · `2` `@64` 1T `8.4m` · `base` MT `4.2m` · `4` `B5b` MT (`@32`+`@64`) `27.5m` · Ckpt pull (`~280 MiB`) `5.5m` | **`~58.6 min`** | **`~USD 0.80`** |
| **Worker 2: Food Fast Arms (`B0`, `B0r24`, `B5a`) + Gate 2** | Gate 2 (`B0r24` fresh scope/stability smoke), continue `B0`/`B5a` `32→64` + fresh `B0r24` `0→64`, eval `B0r24@32` 1T + `6@64` 1T + `12` MT (`6@32` + `6@64`) | Setup `4.0m` · Gate 2 `2.5m` · Train `6` runs `3.0m` · `4` reused NLL `1.0m` · `8` new 1T `20.6m` · `12` MT `50.4m` · Ckpt pull (`~65 MiB`) `1.5m` | **`~83.0 min`** | **`~USD 1.13`** |
| **Worker 3: Sci/Tech Fast Arms (`B0`, `B0r24`, `B5a`)** | Continue `B0` `32→64` + fresh `B0r24`/`B5a` `0→64`, eval `4` fresh `@32` 1T + `6@64` 1T + `12` MT (`6@32` + `6@64`) | Setup `4.0m` · Parity `1.0m` · Train `6` runs `3.5m` · `2` reused NLL `0.5m` · `10` new 1T `25.8m` · `12` MT `50.4m` · Ckpt pull (`~75 MiB`) `2.0m` | **`~87.2 min`** | **`~USD 1.19`** |
| **Worker 4: Sci/Tech `B5b`** | Fresh `B5b` Sci/Tech `0→64` (`2` seeds), eval `2@32` + `2@64` 1T + `4` MT (`2@32` + `2@64`) | Setup `4.0m` · Parity `0.5m` · Train `2` fresh `B5b` `3.5m` · `4` new 1T `16.8m` · `4` MT `27.5m` · Ckpt pull (`~430 MiB`) `8.0m` | **`~60.3 min`** | **`~USD 0.82`** |
| **Total (`N = 64`, draft `~43k` estimate)** | **`16` trajectories · `33` 1T states (`1,980` gens) + `33` MT states (`2,112` gens)** | 4 sequential bounded workers (`work_minutes = 105–110`, `drain_minutes = 125–130`, `guest = 135`, `fleet = 155`) | **`~289 min` (`4.82 hr`)** | **`~USD 3.93`** *(expected band **`USD 3.65–4.40`**)* |
| **Finalized Phase 1 locked `N = 64` (`48.6k` actual tok/theme)** | **`+~2.0 min` training delta across `16` runs for actual `48,619` / `48,467` tokens (`+13%` above draft `~43k`)** | Worker 1 `~59.1m` (`$0.80`) · Worker 2 `~83.5m` (`$1.14`) · Worker 3 `~87.7m` (`$1.19`) · Worker 4 `~60.8m` (`$0.83`) | **`~291 min` (`4.85 hr`)** | **`~USD 3.96`** *(expected band **`USD 3.65–4.45`**)* |

### B. Stretch target: **`N = 80`** matched experiences per theme (`~54k` supervised tokens/theme)

Because evaluation workload (`33` single-turn + `33` multi-turn states) is identical at `N = 64` and `N = 80` and only the additional `16` training steps per trajectory + slightly larger retention-NLL window list change, **`N = 80` adds only `~5 minutes` (`~USD 0.07`) over `N = 64`**:

| Sequential Worker (`1` active L4 at a time) | Incremental delta vs `N = 64` | Projected runtime (`N = 80`) | Projected list cost (`N = 80`) |
|---|---|---:|---:|
| **Worker 1: Food `B5b` + `base` MT + Gate 1** | `+1.0m` training (`32→80` vs `32→64`) + `+0.3m` NLL | **`~59.9 min`** | **`~USD 0.81`** |
| **Worker 2: Food Fast Arms (`B0`, `B0r24`, `B5a`) + Gate 2** | `+1.0m` training + `+0.3m` NLL | **`~84.3 min`** | **`~USD 1.15`** |
| **Worker 3: Sci/Tech Fast Arms (`B0`, `B0r24`, `B5a`)** | `+1.2m` training + `+0.3m` NLL | **`~88.7 min`** | **`~USD 1.21`** |
| **Worker 4: Sci/Tech `B5b`** | `+1.1m` training + `+0.2m` NLL | **`~61.6 min`** | **`~USD 0.84`** |
| **Total (`N = 80`)** | **`+5.4 min` (`+USD 0.07`) over `N = 64`** | **`~294.5 min` (`4.91 hr`)** | **`~USD 4.00`** *(expected band **`USD 3.70–4.50`**)* |

---

## 11. Explicit hypotheses and interpretation criteria

Using ReelGPT's `H0–H4` behavioural ladder combined with optimisation-aware architectural attribution:

| Outcome hypothesis | Required empirical signature (replicated across both seeds `42` & `43`) | Interpretation for ReelGPT |
|---|---|---|
| **H-MLP (`B5a` MLP-specific advantage)** | On **both** Food and Sci/Tech, `B5a` achieves stronger symmetrical double dissociation (`DDI`) and stronger blinded spontaneous/multi-turn transfer (topic return, explanatory analogies, `@32 → @N` growth) than parameter-matched **`B0r24`** (`786k`), while per-module telemetry shows `B5a` achieves this with smaller per-attention-module perturbation and structured MLP adaptation. | Supports Gemma 4's double-wide `12,288` upper MLPs as a uniquely effective vehicle for experiential character transfer, justifying MLP adaptation as ReelGPT's primary architectural path (while still noting per-module optimisation differences transparently). |
| **H-CAP (Final-4 capacity / attention suffices)** | `B0r24` matches or exceeds `B5a` on `DDI`, non-theme lexicons, and blinded multi-turn transfer across both themes (`B5a ≈ B0r24 > B0`) without degrading coherence. | Indicates Stage B.1's `B5a` gain came primarily from final-4 capacity or higher update magnitude rather than MLP-specific structure; simpler `8`-module attention adapters remain competitive. |
| **H-OPT (Optimisation-dynamics confound)** | `B0r24` shows markedly higher total/per-module update norms (`||ΔW_attn||_F`) accompanied by heightened generic drift (`H2`), elevated repetition, or seed instability compared with `B5a`, making a clean MLP-only claim confounded by rank-driven optimisation dynamics. | Explicitly reported as a parameter-matched vs update-matched finding rather than overclaimed as pure MLP isolation; motivates a follow-up update-norm-matched diagnostic if needed. |
| **H-DEPTH (Full-depth wins at higher dose)** | From `@32 → @N`, `B5b` overtakes `B5a` on multi-turn spontaneous topic return, cross-experience synthesis, or genuine character development without losing theme selectivity (`DDI`) or coherence. | Higher dose unlocks full-depth benefits that were noisy at `32` exposures; warrants evaluating `B5b`'s `69 MiB`/user storage and a separate `lr = 1e-4` follow-up. |
| **H-DOSE (`@N > @32` multi-turn character evolution)** | From `@32 → @N`, blinded multi-turn identifiability strengthens (`Food` vs `Sci/Tech` more clearly separable across 4 turns), post-distractor topic return rises, cross-experience blends appear, and/or Gemma's assistant framing loosens naturally while remaining coherent. | Confirms that cumulative sequential exposure (`no replay`) progressively develops a more recognisable pet character. |
| **H-PLATEAU / H2-DRIFT (Saturation or forgetting)** | `DDI` plateaus or declines from `@32 → @N`, `1..32` prefix NLL degrades substantially (interference), or Food and Sci/Tech converge toward shared generic spoken-text drift (`H2`) in multi-turn chats. | Indicates raw next-token sequential LoRA at `lr = 3e-4` reaches an interference or assistant-frame ceiling by `64–80` exposures, pointing toward separate objective/cadence/multimodal studies rather than further corpus scaling. |

**Strict discipline:** No architecture will be chosen on NLL, `||ΔW||_F`, or parameter count alone. Assistant-persona persistence or alteration is observed descriptively — neither preserving nor eliminating Gemma's assistant identity is an optimisation objective.

---

## 12. Next step (Phase 1 complete; Phase 2 awaiting authorisation)

1. **Phase 1 (CPU-only, `$0.00` AWS) — COMPLETE:** Exhausted all `498` unreviewed cached Wikimedia Commons candidates plus `3,409` newly screened Commons page IDs, downloaded and full-pipeline CPU-extracted `170 / 170` eligible videos, verified bit-exact Stage A.2 `1..32` prefix preservation, and locked **`N = 64`** (`48,619` vs `48,467` tokens, `0.313%` spread, `KS = 0.0625`, `44`/`46` creators; [open-video-stage-b2-corpus.md](open-video-stage-b2-corpus.md)).
2. **Phase 2 (AWS `g6.xlarge` GPU execution) — AWAITING EXPLICIT AUTHORISATION:** Implement the Stage B.2 GPU payload builder and runner (`B0r24`, per-module gradient & update-norm telemetry, Gate 1 `B5b` Food `step-32` upload/continuation, Gate 2 `B0r24` fresh smoke, and `STAGE-B2-MT-1` `512`-token multi-turn evaluation at `@32` and `@64`), then execute four sequential bounded L4 workers (**`~291 min`, `~USD 3.96`** finalized estimate for locked `N = 64`).
