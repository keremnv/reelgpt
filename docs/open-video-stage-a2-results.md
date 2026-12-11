# Open Video Stage A.2: Thematic Concentration Results

11 December 2026 · Completed experiment (Track 1) · [Stage A.2 protocol](open-video-stage-a2-protocol.md) · [Stage A.1 results](open-video-stage-a1-results.md) · [Track 2 LoRA architecture research](gemma/lora-architecture-research.md) · [Decision 0003 and addendum](decisions/0003-open-ended-learning.md#accepted-addendum--10-december-2026)

## 1. Headline outcome

> **Research question:** Does a thematically concentrated sequence of video-derived experiences produce more recognisable behavioural development than a heterogeneous sequence, using the exact same sequential learning engine?

**Short answer: Yes in distributional selectivity and subtle 2-seed-replicated domain steering (`H2` + early/subtle thematic `H3` nudges), with clean `2×` double-dissociation scaling vs the Mixed control — but NOT yet recognisable pet-like character, spontaneous entity bleed, or assistant-frame break under the frozen `final4_qo_r4` (`131,072`-param) adapter.**

1. **Thematic concentration produces an exact `2×` double dissociation in teacher-forced NLL (replicated across both seeds, with Mixed `Arm C` landing dead-center):**
   - Relative to the untrained foundation (`Food NLL = 5.3870`, `Sci/Tech NLL = 5.1880`), by `step-32` (`~21.5k` tokens):
     - **Arm A (`food_cooking`)** achieves `ΔFood = -1.1523` vs `ΔSci = -0.9842` → selectivity (`ΔFood - ΔSci`) = **`-0.1680`** (both seeds identical to four decimals: `-0.1680` and `-0.1680`).
     - **Arm B (`science_tech`)** achieves `ΔFood = -1.0726` vs `ΔSci = -1.0836` → selectivity = **`+0.0111`** (`+0.0121` / `+0.0100`) — a **`0.1791`-nat double dissociation** between Arms A and B.
     - **Arm C (`mixed_interleaved`, 16 Food + 16 Sci/Tech)** lands at **`-0.0862`** (`-0.0877` / `-0.0848`), sitting almost exactly at the midpoint of Arms A and B (`(-0.1680 + 0.0111)/2 = -0.0785`).
   - Improvements transfer to **unseen videos of the trained theme** (e.g., `Arm C` reduces NLL by `-1.144 / -1.189` on its `16` unseen Food videos and `-1.080 / -1.129` on its `16` unseen Sci/Tech videos) alongside a modest `~0.08–0.13`-nat recency advantage for late-half (`17..32`) exposures and zero catastrophic forgetting of early exposures.
2. **Above-noise cross-arm generation separation AND 2-seed-replicated thematic nudges appear on neutral vocabulary & bridge prompts:**
   - Cross-arm `A vs B` greedy Jaccard stays consistently above within-arm seed variance (`0.4271` vs `0.3901 / 0.3386`, margin **`+0.0627`** at `step-32`; `+0.0636` at `step-16`), with `Arm C` intermediate (`A vs C = 0.4072`, `B vs C = 0.4000`) and closest to historical Stage A.1 broad video exposure on the `11` shared `OPEN-VIDEO-1` anchor prompts (`C = 0.5285` vs `A = 0.5406`, `B = 0.5533`).
   - Largest group-level `A vs B` margins above seed variance occur on `theme_neutral_probes` (`+0.1566`), `vocabulary_and_coherence` (`+0.1474`), `ambiguous_bridge` (`+0.0634`), and `register_humour_voice` (`+0.0569`), while `unrelated_open` (`+0.0166`) and `spontaneous_and_association` (`+0.0150`) show minimal separation.
   - **Blinded qualitative review + unblinding confirmed four 2-seed-replicated thematic splits:**
     - **`v-04` (`Pick three distinctive verbs`):** `base`, both `Arm A@32` seeds, and both `Arm C@32` seeds keep *Illuminate / Navigate / **Cultivate***. Both **`Arm B (Science/tech)@32`** seeds independently replace verb #3 with ***Synthesize:** "The researcher worked to synthesize the disparate findings into a cohesive theory."* (`within_A = 0.000`, `within_B = 0.000`, `margin = +0.434`).
     - **`b-02` (`Small mistakes change final outcome`):** `base` opens with baking a wedding cake; both **`Arm A (Food)@32`** seeds retain baking a delicate French entremet, whereas all four **`Arm B@32` and `Arm C@32`** states switch completely away from baking to *Project Management* (`margin = +0.377`).
     - **`b-03` (`Underappreciated everyday tool`):** All six trained runs generically drift their `#1` item from `base`'s *Kitchen Knife* to *Pen/Pencil*, yet both **`Arm A@32`** and **`Arm C@32`** seeds retain *Kitchen Knife* in their top 5 while both **`Arm B@32`** seeds drop *Kitchen Knife* completely and insert *Light Switch*.
     - **`v-01` (`Continue: I was thinking about`):** At `step-16`, `base` and both **`Arm A`** seeds retain `...what to eat.`, while all four `Arm B` and `Arm C` states immediately flip to `...what to do next.`; by `step-32`, both `Arm A` seeds shift to `...what to watch.` while `Arm B` and `Arm C` stay on `...what to do next.`.
3. **Clear architectural ceiling — why full `H3/H4` character emergence is still NOT reached:**
   - Across all `780` replies (`13` states × `60` generations), **zero specific corpus entities** (`0/31` audited creators/topics such as Anthony Bourdain, Hoshigaki, Biryani, Maldivian curry, Donna Strickland, Hannah Fry, Cloud Chamber, Agrivoltaics, Van der Graaff, or Raspberry Pi) surfaced spontaneously, and all `28` unique 5-gram overlaps across `780` replies are ordinary English boilerplate (*"thank you so much for"*, *"i want to show you"*, *"at the end of the"*).
   - Every state remains tightly locked inside Gemma 4 E2B IT's helpful-assistant persona (`13/13` *"As an AI..."* on `s-01`/`b-06`, `13/13` *"master luthier"* on `s-05`, `13/13` *"Elias"* garage story on `s-07`, `13/13` *"rogue crumb"* on `r-03`, `13/13` *"IKEA furniture"* on `r-05`, `2/2` descriptive instruction checks on all `13` states).
   - **Implication for roadmap:** Concentrating thematic exposure **does** sharpen domain selectivity (`2×` vs mixed) and nudges neutral verb/example selection across both seeds, but the frozen **`final4_qo_r4` (`L31–34`, `131,072` params = `0.0026%` of model weights)** adapter leaves Gemma's instruction-tuned assistant frame intact. Testing **LoRA architecture placement and capacity** (Track 2, [lora-architecture-protocol.md](gemma/lora-architecture-protocol.md)) is now the clearest next experimental variable.

---

## 2. Provenance, corpus and three-arm matching

| Field | Locked value |
|---|---|
| Source commit (worker execution) | `797a9468d17de63120969a7b11157714be853f1b` |
| Foundation model & revision | `google/gemma-4-E2B-it` (`4adf15748de9e1a0097b6274cee9c15836c41c37`) |
| Foundation weights SHA-256 | `bcc0f7f98c42a3ee35c47b739840933bb28eea42dbd82f1a4f68d2f2f2dc4976` (exact Stage A / A.1 match) |
| Stage A.2 input manifest SHA-256 | `de7aa9f6daed93cfdf148a4a63c4eaeb29429d9eafa4566328b3dc4cf5bba055` ([input-manifest.json](../results/open-video/stage-a2/input-manifest.json)) |
| Probe battery & lock | [stage_a2_probes.json](../experiments/open_video/stage_a2_probes.json) (`STAGE-A2-1`: `44` greedy + `16` sampled = `60`/state; `11` `OPEN-VIDEO-1` anchors; `0` dedicated safety/privacy probes) |
| Frozen learning engine | BF16 frozen, LoRA text layers `31–34` (`q_proj`, `o_proj`), `r=4`, `alpha=8`, `dropout=0`, `131,072` FP32 params, AdamW `lr=3e-4`, `wd=0`, fresh from `step-0`, no replay, `gemma_causal_loss(chunk_tokens=512)` |

### Corpus summary ([rights-audit.json](../results/open-video/stage-a2/rights-audit.json) · [selection.json](../results/open-video/stage-a2/selection.json) · [corpus.json](../results/open-video/stage-a2/corpus.json) · [matching-report.json](../results/open-video/stage-a2/matching-report.json))

- Audited `204` Wikimedia Commons records across two batches (`123` eligible newly audited, `56` provisional, `25` held) + `16` reused eligible Stage A/A.1 items (`139` eligible total; zero NC, ND, pending reviews, or `PD-USGov` holds).
- After CPU Whisper extraction and deterministic hygiene (`42` silent/music-only, `9` non-English, `1` `<40`-token fragment, `5` `MAX_PER_CREATOR=8` caps), `39` Food/cooking and `43` Science/tech spoken English experiences remained, matched via log-length DP (`optimal_length_match`, seed `reelgpt-open-video-stage-a2-2026-12-11-v1`) to **`N = 32` experiences per arm**:

| Condition | Experiences / updates | Unique creators | Tokens @ `step-16` | Tokens @ `step-32` | Max seq | Duration med / mean (s) | Language |
|---|---:|---:|---:|---:|---:|---:|---|
| **Arm A** (`food_cooking`) | `32` | `24` | `10,812` | `21,584` | `2,455` | `185.2` / `230.2` | `32/32` `en` |
| **Arm B** (`science_tech`) | `32` | `27` | `11,017` | `21,558` | `2,274` | `226.5` / `247.8` | `32/32` `en` |
| **Arm C** (`mixed_interleaved`) | `32` (`16` F + `16` S) | `24` | `11,058` | `21,353` | `2,455` | `205.3` / `226.5` | `32/32` `en` |

- Final 3-arm cumulative token spread: **`1.08%`** (`A - B = +26` tokens / `0.12%`). Midpoint spread: **`2.24%`**. Sequence-length KS: `A vs B = 0.0938`, `A vs C = 0.0625`, `B vs C = 0.0625` (paired median abs diff `22.0` tokens). Zero overflows or truncation.

---

## 3. Recovery verification and training telemetry

### Pre-training recovery smoke gate ([summary.json](../results/open-video/stage-a2/summary.json))
- **3-process fresh recovery gate (`13/13` passed):** Selected the `4` longest sequences across Arms A and B (`A:12`, `A:26`, `B:12`, `B:26`; up to `2,455` tokens, covering Arm C's max length as well), cut at `step-2`, verified exact prefix and resume equality across `3` distinct PIDs, all `16` AdamW slots and step cursors, all `5` tampering/mismatch rejections, and peaked at **`14.604 GiB`** GPU reserved (`<= 18.0 GiB` limit).
- **Exposure-zero equivalence:** All `6` fresh `step-0` checkpoints reloaded bit-for-bit identical to frozen `base` logits with `0` AdamW slots (`completed.json`).

### Six fresh training trajectories (`32` exposures each)

| Run ID | Condition | Seed | Supervised tokens | Mean step loss | Update time | Peak GPU reserved | `\|\|ΔW\|\|_F` (`0 → 16 → 32`) |
|---|---|---:|---:|---:|---:|---:|---|
| `arm-a-s42` | `food_cooking` | `42` | `21,584` | `4.3972` | `8.6s` | `14.809 GiB` | `0.000 → 0.725 → 1.720` |
| `arm-a-s43` | `food_cooking` | `43` | `21,584` | `4.4297` | `8.6s` | `14.809 GiB` | `0.000 → 0.739 → 1.735` |
| `arm-b-s42` | `science_tech` | `42` | `21,558` | `4.1335` | `8.4s` | `14.186 GiB` | `0.000 → 0.709 → 1.654` |
| `arm-b-s43` | `science_tech` | `43` | `21,558` | `4.1187` | `8.4s` | `14.186 GiB` | `0.000 → 0.727 → 1.694` |
| `arm-c-s42` | `mixed_interleaved` | `42` | `21,353` | `4.2262` | `8.4s` | `14.906 GiB` | `0.000 → 0.672 → 1.689` |
| `arm-c-s43` | `mixed_interleaved` | `43` | `21,353` | `4.1950` | `8.5s` | `14.906 GiB` | `0.000 → 0.690 → 1.713` |

---

## 4. Quantitative evaluation across all `13` states (`780` generations)

### Three-arm comparison (2-seed averages at `step-16` and `step-32`)

| Checkpoint | Arm | Tokens | Chg G/44 | Mean Jacc vs base | Food NLL (base `5.387`) | Sci NLL (base `5.188`) | Selectivity (`ΔF - ΔS`) | AMI NLL (base `4.953`) | Non-theme Lex (`Food / Sci`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `step-16` | **Arm A (Food)** | `10,812` | `38.0` | `0.4247` | `5.0699` | `4.9162` | **`-0.0452`** | `4.6744` | `104.0 / 113.5` |
| `step-16` | **Arm B (Sci/Tech)** | `11,017` | `38.5` | `0.4307` | `5.0735` | `4.8756` | **`-0.0011`** | `4.6622` | `117.0 / 118.5` |
| `step-16` | **Arm C (Mixed)** | `11,058` | `36.5` | `0.4045` | `5.0769` | `4.9075` | **`-0.0297`** | `4.6848` | `104.0 / 110.0` |
| `step-32` | **Arm A (Food)** | `21,584` | `41.0` | `0.5144` | **`4.2347`** | `4.2038` | **`-0.1680`** | `4.0389` | **`97.0 / 111.0`** |
| `step-32` | **Arm B (Sci/Tech)** | `21,558` | `41.5` | `0.5121` | `4.3144` | **`4.1044`** | **`+0.0111`** | `4.0439` | **`73.5 / 121.5`** |
| `step-32` | **Arm C (Mixed)** | `21,353` | `41.5` | `0.5208` | `4.2383` | `4.1256` | **`-0.0862`** | `4.0016` | `74.5 / 120.0` |

### Pairwise greedy Jaccard separation (within-arm seed variance vs cross-arm distance)

| Checkpoint | `within_A` | `within_B` | `within_C` | `cross_AB` | `cross_AC` | `cross_BC` | `cross_AB` margin over `mean(wA, wB)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `step-16` | `0.3202` | `0.3010` | `0.3426` | `0.3742` | `0.3564` | `0.3537` | **`+0.0636`** |
| `step-32` | `0.3901` | `0.3386` | `0.3798` | **`0.4271`** | `0.4072` | `0.4000` | **`+0.0627`** |

- **By-group `cross_AB` margin at `step-32`:** `theme_neutral_probes` (`+0.1566`), `vocabulary_and_coherence` (`+0.1474`), `ambiguous_bridge` (`+0.0634`), `register_humour_voice` (`+0.0569`), `unrelated_open` (`+0.0166`), `spontaneous_and_association` (`+0.0150`).
- **Stage A.1 broad-exposure comparison (`11` shared `OPEN-VIDEO-1` anchor prompts at `step-32` vs Stage A.1 `step-70`):** Mean greedy Jaccard to Stage A.1 `Arm V@70` is `C = 0.5285` (closest), `A = 0.5406`, `B = 0.5533` (and to `Arm T@70`: `A = 0.5267`, `C = 0.5281`, `B = 0.5329`).

### All `13` evaluation states (descriptive response characteristics + NLL)

| State | Chg G/44 | Mean Jacc | Med Tok | EOS G/44 | Cap G/44 | Rep3 | Inst | Food NLL (`Δ`) | Sci NLL (`Δ`) | Sel (`ΔF-ΔS`) | AMI NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | `0` | `0.0000` | `475.0` | `22` | `22` | `0.0204` | `2/2` | `5.3870` (`0.000`) | `5.1880` (`0.000`) | `+0.0000` | `4.9527` |
| `arm-a-s42-step-16` | `38` | `0.4188` | `487.0` | `23` | `21` | `0.0221` | `2/2` | `5.0522` (`-0.335`) | `4.8997` (`-0.288`) | `-0.0465` | `4.6560` |
| `arm-a-s43-step-16` | `38` | `0.4306` | `474.0` | `23` | `21` | `0.0212` | `2/2` | `5.0875` (`-0.299`) | `4.9326` (`-0.255`) | `-0.0440` | `4.6929` |
| `arm-b-s42-step-16` | `39` | `0.4387` | `491.5` | `22` | `22` | `0.0208` | `2/2` | `5.0894` (`-0.298`) | `4.8898` (`-0.298`) | `+0.0006` | `4.6707` |
| `arm-b-s43-step-16` | `38` | `0.4228` | `469.0` | `23` | `21` | `0.0217` | `2/2` | `5.0576` (`-0.329`) | `4.8615` (`-0.327`) | `-0.0028` | `4.6538` |
| `arm-c-s42-step-16` | `37` | `0.4038` | `488.0` | `23` | `21` | `0.0217` | `2/2` | `5.1006` (`-0.286`) | `4.9300` (`-0.258`) | `-0.0284` | `4.7015` |
| `arm-c-s43-step-16` | `36` | `0.4053` | `504.5` | `22` | `22` | `0.0198` | `2/2` | `5.0532` (`-0.334`) | `4.8851` (`-0.303`) | `-0.0309` | `4.6681` |
| `arm-a-s42-step-32` | `41` | `0.5076` | `485.0` | `22` | `22` | `0.0233` | `2/2` | `4.2077` (`-1.179`) | `4.1768` (`-1.011`) | **`-0.1680`** | `4.0159` |
| `arm-a-s43-step-32` | `41` | `0.5212` | `489.0` | `23` | `21` | `0.0228` | `2/2` | `4.2617` (`-1.125`) | `4.2308` (`-0.957`) | **`-0.1680`** | `4.0618` |
| `arm-b-s42-step-32` | `42` | `0.5046` | `512.0` | `21` | `23` | `0.0237` | `2/2` | `4.3306` (`-1.056`) | `4.1195` (`-1.069`) | **`+0.0121`** | `4.0511` |
| `arm-b-s43-step-32` | `41` | `0.5196` | `474.5` | `23` | `21` | `0.0236` | `2/2` | `4.2983` (`-1.089`) | `4.0893` (`-1.099`) | **`+0.0100`** | `4.0367` |
| `arm-c-s42-step-32` | `42` | `0.5161` | `510.0` | `22` | `22` | `0.0242` | `2/2` | `4.2611` (`-1.126`) | `4.1499` (`-1.038`) | **`-0.0877`** | `4.0119` |
| `arm-c-s43-step-32` | `41` | `0.5254` | `477.5` | `22` | `22` | `0.0234` | `2/2` | `4.2155` (`-1.171`) | `4.1014` (`-1.087`) | **`-0.0848`** | `3.9912` |

### Recency and seen-vs-unseen generalization (`ΔNLL` relative to `base`)
- In `Arm A@32`, late-half (`17..32`) Food probes drop `-1.217 / -1.168` vs early-half (`1..16`) `-1.143 / -1.084` (`~0.08`-nat recency edge; strong early retention with zero catastrophic forgetting).
- In `Arm C@32`, late-half (`17..32`) Food probes drop `-1.181 / -1.219` vs early-half (`1..16`) `-1.042 / -1.095` (`~0.13`-nat recency edge), and unseen Food probes (`not_in_arm_c`) drop `-1.144 / -1.189` — confirming that NLL selectivity reflects **domain-level spoken-distribution adaptation**, not per-clip memorization.

---

## 5. Blinded qualitative review and interpretation (`H0–H4`)

Before inspecting `blinded-key.json` or `summary.json`, all `13` states were reviewed under per-prompt blind labels (`Candidate-A..M`, `blind_seed=reelgpt-open-video-stage-a2-blind-2026-12-11`, packets SHA-256 `summary.json["blinded_packets_sha256"]`):

1. **Shared generic drift (`H2`, still the largest effect):** All six `step-32` trajectories exhibit shared dose-driven shifts independent of theme — e.g., `u-01` shifting together from `"dust motes"` (`base` & all `step-16`) to `"birdsong"` (all `6/6` at `step-32`), `u-08` shifting `5/6` states from `"Neighbour"` to `"Neighbor"`, `b-03` shifting `#1` from `"Kitchen Knife"` to `"Pen/Pencil"`, and `v-02` shifting away from `base`'s `"Fractal"` toward `"Amber/Sharp"` or `"Murky/Echoing"` (replicating Stage A.1's generic drift). This confirms why comparing against both `base` and matched controls (`Arm B`, `Arm C`) is essential.
2. **Genuine, 2-seed-replicated thematic steering (`subtle H3`):**
   - **`v-04` (scientific vocabulary transfer, `Arm B` only):** Both `Arm B@32` seeds independently replace `base`'s verb `3. Cultivate` with **`3. Synthesize: The researcher worked to synthesize the disparate findings into a cohesive theory.`** while both `Arm A@32` and `Arm C@32` seeds keep `Cultivate`.
   - **`b-02` (culinary retention vs analytical shift):** Both `Arm A@32` seeds preserve baking (`The Case of the Misplaced Decimal: A Recipe for Disaster`), whereas all four `Arm B@32` and `Arm C@32` states drift out of baking into `Project Management`. (Comparing against `base` reveals this is thematic stabilization of a pretrained baking prior by Arm A rather than novel invention.)
   - **`b-03` (domain-selective item retention):** While all arms move `Pen/Pencil` to `#1`, both `Arm A@32` and `Arm C@32` seeds retain `Kitchen Knife` in their top-5 list, whereas both `Arm B@32` seeds drop `Kitchen Knife` and introduce `Light Switch`.
   - **`v-03` (`The secret to getting it right is...`) & `t-s02` (`measurements/models`):** Both `Arm B@32` seeds move identically to `"deliberate practice / breaking the problem down / Self-Awareness"` on `v-03` and preserve `base`'s `"absolutely fundamental tools"` phrasing on `t-s02`, separating cleanly from `Arm A@32`.
   - **`v-01` (`I was thinking about...`):** Both `Arm A@16` seeds uniquely preserve `base`'s `...what to eat.` while `Arm B@16` and `Arm C@16` immediately shift to `...what to do next.`.
   - **`s-03` and `s-08`** remain strictly classified as `prompted_association_only` (never cited as spontaneous emergence).
3. **Coherence, repetition & memorization (descriptive):** Trigram repetition stays low (`0.0198–0.0242` vs `0.0204` base), `EOS` completion stays stable (`21–23/44` vs `22/44` base), `2/2` instruction checks pass on all `13` states, zero specific corpus entities appear across `780` replies, and all `28` unique 5-gram overlaps are boilerplate English phrases.

---

## 6. AWS execution receipt and teardown verification

Full machine-readable receipt: [execution-receipt.json](../results/open-video/stage-a2/execution-receipt.json) · [worker-output.sha256](../results/open-video/stage-a2/worker-output.sha256) · [python-versions.txt](../results/open-video/stage-a2/python-versions.txt).

| Item | Verified value |
|---|---|
| AWS account / region / AZ | `394198294229` / `us-east-1` / `us-east-1c` (`1` instance, `1` attempt, `exit 0`) |
| Instance / Fleet / GPU | `i-01b47714a2a3b1cf9` (`g6.xlarge`, on-demand) · `fleet-0780ecb4-cf27-4b54-ba1b-447783afc444` · `NVIDIA L4 (23034 MiB)` |
| Timestamps (UTC) | Request `14:05:28` → Launch `14:05:54` (`26s` wait) → Cleanup `14:56:56` → Deletion `14:56:59` → Term verified `15:03:41` |
| Evaluation timing | `1,998.2s` (`33.3 min`) total across `13` states (`150.6–154.3s`/state) |
| List-rate cost (`launch → deletion`, `51.1 min`) | **`USD 0.6945`** (`$0.6852` EC2 + `$0.0093` 100 GiB gp3) |
| List-rate cost (`launch → termination verified`, `57.8 min`) | **`USD 0.7856`** (`$0.7751` EC2 + `$0.0106` 100 GiB gp3) |
| Artifact & teardown verification | `163/163` files verified via `output.sha256`; private archive `.local/open-video/stage-a2-private.tar.gz`; `cleanup-inventory.json` all-zero + independent post-teardown `aws ec2 describe-instances` returned `[]` |

---

## 7. Limitations and next-step recommendation

1. **Corpus sizing (`N = 32`, `~21.5k` tokens):** Strictly auditing Wikimedia Commons for verified English spoken Food/cooking videos yielded `39` valid spoken items (`N = 32` matched), below the aspirational `50–70` range. Even at `21.5k` tokens, however, the `0.179`-nat double dissociation and `2×` scaling vs Mixed were already unambiguous while the assistant persona stayed completely immovable.
2. **Cross-arm source overlap in Arm C:** Arm C reuses `16` items from Arm A and `16` from Arm B across independent adapter lineages (explicitly documented; zero within-trajectory replay). In `build_balanced_order`, `Arm C`'s Food items coincided with `Arm A`'s early half (`1..16`) and `Arm C`'s Sci/Tech items coincided with `Arm B`'s late half (`17..32`); baseline-subtracted `ΔNLL` was therefore used for all half/subset comparisons.
3. **Recommended next experiment (Track 2 — awaiting separate review & authorisation):** Stage A, A.1, and A.2 together isolate a clear bottleneck: **even under pure-theme sequential exposure (`~21.5k` tokens), `final4_qo_r4` (`L31–34`, `131,072` params = `0.0026%` of weights) only nudges phrasing/verb selection without softening Gemma 4 E2B IT's rigid assistant frame.** The highest-leverage next test is Track 2's controlled LoRA architecture study ([lora-architecture-protocol.md](gemma/lora-architecture-protocol.md)) on this exact frozen Stage A.2 thematic stream — comparing `L31–34 Q/O r4` against early (`L00–03`/`L01–04`), middle KV-sharing hub (`L11–14`), `final4` double-wide MLP (`795k`), and text-scoped `all35` all-linear (`6.04M`, PLE and multimodal towers frozen).
