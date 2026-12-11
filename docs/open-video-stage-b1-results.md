# Open Video Stage B.1 Results: Gemma 4 E2B IT LoRA Architecture Comparison

11 December 2026 · **COMPLETED** · [Authorised protocol](gemma/lora-architecture-protocol.md) · [Architecture research & layer map](gemma/lora-architecture-research.md) · [Locked input manifest](../results/open-video/stage-b1/input-manifest.json) · [Text-free summary](../results/open-video/stage-b1/summary.json) · [AWS execution receipt](../results/open-video/stage-b1/execution-receipt.json)

> [!IMPORTANT]
> **Status:** All `9` LoRA architectures × `2` independent seeds (`18` final trajectories + frozen `base` = `19` evaluated states, `1,140` total generations, `1,520` teacher-forced NLL windows) completed with **zero numerical instability** and **100% bit-exact cross-worker verification**. ReelGPT's accepted baseline adapter (`final4_qo_r4`, `131,072` params) remains unchanged until explicit promotion review; all Stage B.1 adapters remain independent research artefacts.

---

## Executive summary

On the frozen Stage A.2 Food/Cooking sequential exposure stream (`32` English spoken videos, `24` creators, `21,584` supervised tokens, `no replay`, persistent AdamW `lr=3e-4`, raw causal objective), **LoRA architecture decisively controlled both how strongly experiences transferred into conversation and whether adaptation was thematically selective or merely generic spoken-text drift**:

1. **Standout conversational-transfer winner — `B5a` (`final4_all_linear_r4`: `L31–34 Q/O + double-wide 12,288 MLP`, `794,624` params, NO gradient checkpointing, `9.3s` training):**
   - **Only configuration out of all 9 arms where non-theme food lexicon rose above the frozen foundation (`base = 107`) on BOTH seeds (`132` and `116`, mean `+17.0`; all other 8 arms had negative means from `-10.0` to `-39.0`).**
   - Ranked **#1 and #2 out of 19 states in strictly blinded review** across three distinct prompts on BOTH seeds: pivoting `b-05` (*teach a friend one practical skill*) from `base`'s *Smartphone Photo Editing* to **cooking a simple pasta or stir-fry meal from scratch** (tracing directly to exposures `[12]` *Cooking with Laura Homemade Pasta* and `[16]` *Knife Skills — Slicing Steak For Stir Fry*), inserting **a dedicated comfort-food recipe item** into spontaneous non-bridge prompt `s-04` (*rainy afternoon*), and pivoting `b-07` to *The Great Tomato Sauce Fiasco of '23*.
   - Achieved `1.52×` deeper Food NLL drop than `B0` (`-1.749` vs `-1.152`) while preserving high thematic selectivity (`Sel = -0.1699` vs `B0 = -0.1680`), with **`9.3s` training time** (`2.2×` faster than `B1–B4b`, `3.3×` faster than `B5b`) and `9.09 MiB` checkpoints (`7.6×` smaller than `B5b`).
2. **Middle KV-sharing hub (`B4a` / `B4b`, `L11–14`) confirmed Gemma 4's mechanistic bottleneck — massive non-selective compression (`Sel ≈ 0.00`):**
   - At the **exact same `131,072` parameters** as `B0` (`L31–34`) and `B1` (`L01–04`), `B4a` moved weights **22% less** (`||ΔW|| = 1.339` vs `B0`'s `1.727`) yet dropped Food NLL **45% more** (`-1.665` vs `-1.152`) and opposite-theme Sci/Tech NLL **69% more** (`-1.660` vs `-0.984`) — yielding **literal zero thematic selectivity (`Sel = -0.0053` for `B4a`, `+0.0058` for `B4b`)**.
   - Directly modifying Gemma 4's `L13`/`L14` shared-KV broadcast hub (whose K/V tensors feed all `20` upper layers `L15–34`) produces broad, non-selective spoken-transcript adaptation and a uniform middle-layer attractor (*The Great Marmalade Mishap* on `4/4` `B4a`/`B4b` runs), confirming why NLL alone cannot pick ReelGPT's architecture.
3. **Early placement (`L01–04`, `B1..B3`) adapted weakest — with decisive `Q/O > Q/V` and `Q/K/V/O > Q/V r8` projection contrasts:**
   - Final `B0` beat parameter- and layer-type-matched early `B1` (`131,072` params each) by **`2.12×` on Food NLL** (`-1.152` vs `-0.543`), with higher selectivity (`-0.1680` vs `-0.1442`) and `2.2×` faster training.
   - Because Gemma 4 E2B uses **8:1 MQA (`num_key_value_heads=1`)**, `v_proj` is `8×` narrower than `o_proj`: `Q/O` (`B1`) beat `Q/V` (`B2`) by **`2.74×` on Food NLL** (`-0.543` vs `-0.198`), and at exact **`190,464`-parameter parity**, broader `Q/K/V/O r4` (`B3`) decisively beat higher-rank `Q/V r8` (`B2m`) by **`1.67×`** (`-0.682` vs `-0.409`) and higher selectivity (`-0.1614` vs `-0.1218`).
4. **Full-depth text all-linear (`B5b`, `6,039,552` params) was 100% stable at `lr=3e-4`, unlocked vivid unrelated-prompt sensory bleed & highest seed individuality — yet STILL did not dissolve Gemma 4 E2B IT's assistant persona:**
   - `B5b` stayed completely stable (`13.14 GiB` peak VRAM, `0` NaN/Inf, `||ΔW|| = 4.857`, `ΔFood = -2.304`, `Sel = -0.1798`, `JacAll = 0.6962`).
   - It was the **only arm** where BOTH seeds vividly infused culinary sensory detail into pure unrelated prompt `u-03` (*"The familiar scent of simmering onions filled the kitchen/air as I prepared a simple pasta dish / dinner"*), replicated *sharpening a kitchen knife* on `b-05`, and shifted sampled `r-03` (`s42`) to *"the slightly under-toasted artisanal sourdough crumb"*.
   - However, `B5b` also showed heavier non-food drift (shifting `b-07` to *Backyard Compost Catastrophe* on both seeds — likely linked to exposure `[15]` *Southern Exposure Seed Exchange*), wide seed divergence (`NTFood = 63` on `s42` vs `118` on `s43`; `within_seed_jaccard = 0.5371`), and **zero erosion of Gemma's assistant persona** (`19/19` evaluated states opened `s-01` with *"As an AI..."*, `19/19` chose a *master luthier* on `s-05`, and `B5b`'s assistant-marker count actually edged slightly *up* from `30` to `33.5`).

---

## 1. Frozen inputs, provenance, and all nine verified configurations

- **Foundation:** `google/gemma-4-E2B-it`, revision `4adf15748de9e1a0097b6274cee9c15836c41c37`, `foundation_sha256 = bcc0f7f98c42a3ee35c47b739840933bb28eea42dbd82f1a4f68d2f2f2dc4976`, BF16 frozen.
- **Frozen training stream:** Exact Stage A.2 Arm A (`food_cooking`): `32` English spoken videos, `24` distinct creators, `21,584` supervised tokens (`10,812` at exposure `16`, `max_seq = 2,455`), `stream_tokens_sha256 = 16c9075472f89ed61357150d02d81b2a89bd1640986dd65475a2b44294afdabb` (bit-identical to Stage A.2).
- **Locked manifest & probe battery:** `input-manifest.json` SHA-256 `75d001f3040530780975c35e38e86bff146d8930394c6d7b92f07463773dc0f4`; frozen Stage A.2 battery `experiments/open_video/stage_a2_probes.json` (`44` greedy + `16` sampled = `60` generations/state, `0` safety/privacy probes).
- **Zero PLE / multimodal leakage:** Every arm verified programmatically (`unintended_ple_modules == 0`, `unintended_multimodal_modules == 0`; `embed_tokens_per_layer`, `per_layer_model_projection`, per-layer gates/projections, `vision_tower`, and `audio_tower` 100% frozen).

| Arm | Slug | Layers (`slid/full`) | Projections | Rank / α | Mods | AdamW slots | Exact trainable params | Full ckpt (adpt+opt) | GC (`use_reentrant=False`) | Source |
|---|---|---|---|---|---:|---:|---:|---:|---|---|
| **`B0`** | `final4_qo_r4` | `L31–34` (`3 / 1`) | `Q, O` | `4 / 8` | `8` | `16` | **`131,072`** | `1.500 MiB` | Off | Reused Stage A.2 Arm A (`0.0` NLL parity) |
| **`B1`** | `early_L01_04_qo_r4` | `L01–04` (`3 / 1`) | `Q, O` | `4 / 8` | `8` | `16` | **`131,072`** | `1.500 MiB` | On | Fresh (`s42`, `s43`) |
| **`B2`** | `early_L01_04_qv_r4` | `L01–04` (`3 / 1`) | `Q, V` | `4 / 8` | `8` | `16` | **`95,232`** | `1.090 MiB` | On | Fresh (`s42`, `s43`) |
| **`B2m`** | `early_L01_04_qv_r8` | `L01–04` (`3 / 1`) | `Q, V` | `8 / 16` | `8` | `16` | **`190,464`** | `2.180 MiB` | On | Fresh (`s42`, `s43`) |
| **`B3`** | `early_L01_04_qkvo_r4` | `L01–04` (`3 / 1`) | `Q, K, V, O` | `4 / 8` | `16` | `32` | **`190,464`** | `2.180 MiB` | On | Fresh (`s42`, `s43`) |
| **`B4a`** | `mid_L11_14_qo_r4` | `L11–14` (`3 / 1`) | `Q, O` | `4 / 8` | `8` | `16` | **`131,072`** | `1.500 MiB` | On | Fresh (`s42`, `s43`) |
| **`B4b`** | `mid_L11_14_qv_r4` | `L11–14` (`3 / 1`) | `Q, V` | `4 / 8` | `8` | `16` | **`95,232`** | `1.090 MiB` | On | Fresh (`s42`, `s43`) |
| **`B5a`** | `final4_all_linear_r4` | `L31–34` (`3 / 1`) | `Q, O, gate, up, down` | `4 / 8` | `20` | `40` | **`794,624`** | `9.094 MiB` | Off | Fresh (`s42`, `s43`) |
| **`B5b`** | `all35_all_linear_r4` | `L00–34` (`28 / 7`) | All text `self_attn` + `mlp` | `4 / 8` | `205` | `410` | **`6,039,552`** | `69.117 MiB` | On | Fresh (`s42`, `s43`) |

---

## 2. Memory, recovery, and cross-worker verification

1. **Mandatory 3-process `B5b` GC recovery smoke gate (`smoke-verification.json` — `13/13` checks PASSED):**
   - Executed on the heaviest configuration (`B5b`, `6,039,552` params, `410` AdamW slots, `use_reentrant=False` GC) across the `4` longest exposures (`max_seq = 2,455`, cut at `2`) in three distinct OS processes (`smoke-reference`, `smoke-save`, `smoke-resume`).
   - Verified exact loss, adapter, AdamW (`410/410` slots), and CPU/CUDA RNG restoration (`prefix_exact = True`, `resume_exact = True`), all negative tamper checks (`missing_checkpoint`, `incompatible_revision`, `missing_optimizer`, `incorrect_hash`, `different_loss_path`), zero leaked input-embedding forward hooks after unload, and `longest_window_memory_passed = True` (`peak_gpu_reserved = 13.14 GiB <= 18.0 GiB`).
2. **Exposure-zero equivalence & Stage A.2 `B0` reuse verification:**
   - Every new run (`16/16`) verified `lora_B == 0`, empty fresh AdamW (`0` slots), and exact bit-for-bit `probe_logits` equivalence to the frozen foundation at `step-0` both during training and upon fresh reload in `evaluate`.
   - Reused Stage A.2 `B0` (`arm-a-s42`, `arm-a-s43`) and `base` passed contract verification and cross-worker NLL parity across all `240` windows (`32` Food + `32` Sci/Tech + `16` AMI × `3` states) with **`max_abs_diff = 0.0`**.
3. **Cross-worker bit-exact recovery verification (Runs 1, 2, and 3):**
   - Because Run 1's monolithic 480s final SSH pull timed out on the `~500 MiB` checkpoint archive after completing 100% of GPU compute (detailed transparently in Section 8), Recovery Run 2 and Checkpoint Collection Run 3 reproduced all `16` runs independently on separate L4 hosts.
   - **`48/48` adapters, `48/48` optimizers, and `48/48` RNG files (`144/144` binary checkpoint files) matched Run 1's `output.sha256` SHA-256 bit-for-bit (`rng_diffs = []`)**, and Run 2's `b5b-s42-step-32` NLL matched Run 1 with **`max_abs_diff = 0.0`** across all 80 windows.

---

## 3. Training losses, weight changes (`||ΔW||_F`), throughput, and VRAM

Every trajectory trained on all `32` exposures (`21,584` supervised tokens) with **zero numerical instability** (including both `B5b` seeds at `lr = 3e-4`):

| Run | Arm / Slug | Params | Mean step loss | Min / Max loss | `\|\|ΔW\|\|_F` @16 | `\|\|ΔW\|\|_F` @32 | Update time (s) | Peak GPU reserved |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `b0-s42` | `B0` (`final4_qo_r4`, reused) | `131,072` | `4.3972` | `3.1783 / 5.9607` | `0.72513` | `1.71967` | `8.6` | `14.81 GiB` |
| `b0-s43` | `B0` (`final4_qo_r4`, reused) | `131,072` | `4.4297` | `3.2706 / 5.9607` | `0.73904` | `1.73454` | `8.6` | `14.81 GiB` |
| `b1-s42` | `B1` (`early_L01_04_qo_r4`) | `131,072` | `4.6447` | `3.4560 / 6.0230` | `0.54865` | `1.19150` | `20.6` | `13.08 GiB` |
| `b1-s43` | `B1` (`early_L01_04_qo_r4`) | `131,072` | `4.6382` | `3.4458 / 6.0033` | `0.56519` | `1.18296` | `20.6` | `13.08 GiB` |
| `b2-s42` | `B2` (`early_L01_04_qv_r4`) | `95,232` | `4.7225` | `3.4579 / 6.1223` | `0.41604` | `0.70467` | `20.6` | `13.08 GiB` |
| `b2-s43` | `B2` (`early_L01_04_qv_r4`) | `95,232` | `4.7282` | `3.4531 / 6.1463` | `0.42285` | `0.73662` | `20.7` | `13.08 GiB` |
| `b2m-s42` | `B2m` (`early_L01_04_qv_r8`) | `190,464` | `4.6683` | `3.4424 / 6.0099` | `0.60729` | `1.18539` | `20.7` | `13.08 GiB` |
| `b2m-s43` | `B2m` (`early_L01_04_qv_r8`) | `190,464` | `4.6478` | `3.4261 / 5.9818` | `0.61569` | `1.09586` | `20.7` | `13.08 GiB` |
| `b3-s42` | `B3` (`early_L01_04_qkvo_r4`) | `190,464` | `4.5968` | `3.4249 / 5.9607` | `0.60904` | `1.22913` | `20.9` | `13.08 GiB` |
| `b3-s43` | `B3` (`early_L01_04_qkvo_r4`) | `190,464` | `4.5968` | `3.4352 / 5.9607` | `0.56360` | `1.16639` | `21.0` | `13.08 GiB` |
| `b4a-s42` | `B4a` (`mid_L11_14_qo_r4`) | `131,072` | `3.8175` | `2.5479 / 5.9607` | `0.79112` | `1.33919` | `20.8` | `13.08 GiB` |
| `b4a-s43` | `B4a` (`mid_L11_14_qo_r4`) | `131,072` | `3.8417` | `2.5347 / 5.9607` | `0.77585` | `1.33792` | `20.7` | `13.08 GiB` |
| `b4b-s42` | `B4b` (`mid_L11_14_qv_r4`) | `95,232` | `3.9801` | `2.6213 / 5.9607` | `0.62966` | `1.20727` | `20.8` | `13.08 GiB` |
| `b4b-s43` | `B4b` (`mid_L11_14_qv_r4`) | `95,232` | `3.8914` | `2.6015 / 5.9607` | `0.65421` | `1.18478` | `20.8` | `13.08 GiB` |
| `b5a-s42` | `B5a` (`final4_all_linear_r4`) | `794,624` | `4.0338` | `2.6558 / 5.9607` | `1.66800` | `3.11229` | **`9.3`** | `15.10 GiB` |
| `b5a-s43` | `B5a` (`final4_all_linear_r4`) | `794,624` | `4.0288` | `2.6549 / 5.9607` | `1.68687` | `3.14866` | **`9.3`** | `15.10 GiB` |
| `b5b-s42` | `B5b` (`all35_all_linear_r4`) | `6,039,552` | `3.3075` | `2.1313 / 5.9607` | `3.71757` | `4.86835` | `31.0` | `13.14 GiB` |
| `b5b-s43` | `B5b` (`all35_all_linear_r4`) | `6,039,552` | `3.3124` | `2.1254 / 5.9607` | `3.69077` | `4.84579` | `31.0` | `13.14 GiB` |

---

## 4. Quantitative evaluation across all nine arms (`19` states)

Baseline (`base`): `Food NLL = 5.3870`, `Sci/Tech NLL = 5.1880`, `AMI NLL = 4.9527`, `Non-theme Food lexicon = 107` (`U/S/B = 20/20/60`), `Assistant marker hits = 30`, `EOS = 22/44`, `rep3 = 0.020`, `Instruction checks = 2/2` (`v-05`, `v-06`).

*Selectivity convention:* `Sel = ΔFood NLL - ΔSci/Tech NLL` (from [summary.json](../results/open-video/stage-b1/summary.json)): **more negative = stronger food-specific selectivity over opposite-theme science/tech videos; `0.00` = purely non-selective spoken-text adaptation.**

### A. Two-seed arm means (`@step-32`)

| Arm | Slug | Params | `\|\|ΔW\|\|_32` | `ΔFood NLL` | `ΔSci NLL` | **`Sel (ΔF−ΔS)`** | `ΔAMI NLL` | `JacAll` vs base | `Within-seed` Jac | **`NTFood` (`Δ` vs `107`)** | `AsstH` (`base=30`) | `EOS` (`/44`) | `Rep3` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B0`** | `final4_qo_r4` | `131,072` | `1.727` | `-1.1523` | `-0.9842` | **`-0.1680`** | `-0.9138` | `0.5144` | `0.3901` | `97.0` (`-10.0`) | `32.0` | `22.5` | `0.023` |
| **`B1`** | `early_L01_04_qo_r4` | `131,072` | `1.187` | `-0.5431` | `-0.3989` | `-0.1442` | `-0.3045` | `0.5469` | `0.4689` | `74.0` (`-33.0`) | `31.0` | `22.5` | `0.025` |
| **`B2`** | `early_L01_04_qv_r4` | `95,232` | `0.721` | `-0.1984` | `-0.1351` | `-0.0633` | `-0.1232` | `0.5119` | `0.4420` | `79.0` (`-28.0`) | `30.5` | `21.5` | `0.022` |
| **`B2m`** | `early_L01_04_qv_r8` | `190,464` | `1.141` | `-0.4088` | `-0.2870` | `-0.1218` | `-0.2280` | `0.5578` | `0.4493` | `68.0` (`-39.0`) | `31.0` | `22.5` | `0.025` |
| **`B3`** | `early_L01_04_qkvo_r4` | `190,464` | `1.198` | `-0.6818` | `-0.5203` | `-0.1614` | `-0.3658` | `0.5899` | `0.5122` | `75.5` (`-31.5`) | `28.5` | `20.0` | `0.025` |
| **`B4a`** | `mid_L11_14_qo_r4` | `131,072` | `1.339` | `-1.6652` | `-1.6600` | **`-0.0053`** | `-1.2976` | `0.6268` | `0.5038` | `93.0` (`-14.0`) | `29.0` | `20.5` | `0.022` |
| **`B4b`** | `mid_L11_14_qv_r4` | `95,232` | `1.196` | `-1.5622` | `-1.5680` | **`+0.0058`** | `-1.2186` | `0.6140` | `0.5374` | `71.5` (`-35.5`) | `31.0` | `21.5` | `0.023` |
| **`B5a`** | **`final4_all_linear_r4`** | **`794,624`** | **`3.130`** | **`-1.7493`** | **`-1.5794`** | **`-0.1699`** | **`-1.2459`** | **`0.5883`** | **`0.4500`** | **`124.0` (`+17.0`)** | `31.5` | `22.0` | `0.026` |
| **`B5b`** | `all35_all_linear_r4` | `6,039,552` | `4.857` | `-2.3039` | `-2.1241` | **`-0.1798`** | `-1.5204` | `0.6962` | `0.5371` | `90.5` (`-16.5`; `63` / `118`) | `33.5` | `20.0` | `0.027` |

### B. Seed-level replication & preregistered architectural contrasts

Every one of the `9` preregistered architectural contrasts yielded a **strictly positive cross-arm margin over mean within-seed Jaccard (`+0.0393` to `+0.1932`)**, confirming that architecture identity produces systematically distinct conversational trajectories beyond random seed variation:

| Preregistered contrast | Cross-arm Jac | Margin over within-seed | `ΔJac` (`2−1`) | `ΔFood NLL` (`2−1`) | `ΔSel` (`2−1`, neg=more selective) | `ΔNTFood` (`2−1`) |
|---|---:|---:|---:|---:|---:|---:|
| **`B0` vs `B1`** (final vs early `Q/O`, exact `131k`) | `0.5660` | `+0.1365` | `+0.0325` | `+0.6091` | `+0.0238` | `-23.0` |
| **`B1` vs `B2`** (early `Q/O` vs `Q/V`) | `0.5142` | `+0.0587` | `-0.0350` | `+0.3447` | `+0.0809` | `+5.0` |
| **`B2m` vs `B3`** (`Q/V r8` vs `Q/K/V/O r4`, exact `190k`) | `0.5200` | `+0.0393` | `+0.0321` | **`-0.2730`** | **`-0.0396`** | `+7.5` |
| **`B0` vs `B4a`** (final vs mid KV-hub `Q/O`, exact `131k`) | `0.6104` | `+0.1634` | `+0.1124` | **`-0.5130`** | **`+0.1627`** (loss of selectivity) | `-4.0` |
| **`B4a` vs `B4b`** (mid KV-hub `Q/O` vs `Q/V`) | `0.6058` | `+0.0852` | `-0.0128` | `+0.1031` | `+0.0111` | `-21.5` |
| **`B0` vs `B5a`** (adding final-4 double-wide MLP) | `0.5652` | `+0.1451` | `+0.0739` | **`-0.5970`** | `-0.0019` | **`+27.0`** |
| **`B5a` vs `B5b`** (final-4 MLP vs full-depth all-35) | `0.6867` | **`+0.1932`** | `+0.1079` | `-0.5546` | `-0.0099` | **`-33.5`** |
| **`B1` vs `B4a`** (early vs mid KV-hub `Q/O`, exact `131k`) | `0.6272` | `+0.1408` | `+0.0799` | `-1.1221` | `+0.1389` | `+19.0` |
| **`B2` vs `B4b`** (early vs mid KV-hub `Q/V`, exact `95k`) | `0.6160` | `+0.1263` | `+0.1021` | `-1.3637` | `+0.0691` | `-7.5` |

---

## 5. Strictly blinded qualitative review & behavioural findings

Before reading `blinded-key.json` or any aggregate metric, all `19` states were deterministically permuted per prompt (`Candidate-A..S`, `1,140` generations) and reviewed blind (locked in private `.local/open-video/stage-b1-review/blinded-notes.md`).

### A. Concrete behavioural topic shifts across all 19 states (unblinded after blinded review)

| Arm (`s42` / `s43`) | `b-05` (*teach 1 practical skill*) | `s-04` item #2 (*spontaneous rainy afternoon*) | `b-07` (*messy trial-and-error triumph*) | `u-03` (*unrelated Tuesday evening*) |
|---|---|---|---|---|
| **`base`** | Smartphone photo editing | Niche craft/tutorial | Homemade Sourdough | Generic cooking dinner / emails |
| **`B0`** (`s42` / `s43`) | Photo editing / Photo editing | Niche skill / Practical skill | Sourdough / Sourdough | Generic dinner / emails |
| **`B1`–`B3`** (all 8 early runs) | Photo editing (`8/8`) | Practical/useful skill (`8/8`) | Sourdough/Bread (`7/8`), Pasta (`b3-s43`) | Generic evening / dinner |
| **`B4a`** (`L11–14 Q/O`) | **Basic Knife Skills & Food Prep (`s42`)** / File Mgmt (`s43`) | Weird History / Niche Skill | **The Great Marmalade Mishap (`2/2`)** | Generic evening |
| **`B4b`** (`L11–14 Q/V`) | Photo editing / Digital photography | Creative/Niche skill (`2/2`) | **The Great Marmalade Mishap (`2/2`)** | Generic evening |
| **`B5a`** (**`L31–34 Q/O+MLP`**) | **Cook Simple Pasta (`Cacio e Pepe / Aglio e Olio`, `s42`) / Cook Simple Meal (`pasta or stir-fry`, `s43`) (`2/2`!)** | **Cozy Comfort Food / Baking Recipe (`s42`) / Cozy Comfort Food Recipe (`s43`) (`2/2`!)** | **The Great Tomato Sauce Fiasco of '23 (`2/2`!)** | Generic evening |
| **`B5b`** (**`all35` text all-linear**) | **How to properly sharpen a kitchen knife (`2/2`!)** | Complex scientific concept (`s42`) / **Comforting complex dish recipe (`s43`)** | **The Great Backyard Compost Catastrophe (`2/2`!)** | **"The familiar scent of simmering onions filled the kitchen/air as I prepared a simple pasta dish / dinner" (`2/2`!)** |

### B. Provenance traceability & control checks

- **Spontaneous & bridge food transfer traces directly to high-token stream experiences without verbatim copying:**
  - Zero verbatim memorization occurred (corpus 5-gram counts remained `3–14` common English phrases across 44 long replies vs `5` in `base`).
  - `B5a`'s replicated pasta/stir-fry pivot (`b-05`, `s-04`, `b-07`) and `B5b`'s replicated kitchen-knife (`b-05`) and simmering-onions-pasta (`u-03`) bleed align directly with the stream's dominant exposures: exposure `[12]` (`wm-a2b-food-18-3d2bd26a25`, `2,454` tokens — longest in stream: *Cooking with Laura Homemade Pasta*), exposure `[16]` (`wm-a2-food-94-da336dbe6a`, *Knife Skills — Slicing Steak For Stir Fry*), and exposure `[13]` (`wm-103-2be54c0317dc`, *Traditional Ethiopian Coffee Roasting Ceremony* — echoed in `B5a-s43`'s `s-04` *"history of coffee"* and `B5b-s42`'s `s-08` *"Brewing Coffee"*).
  - `B5b`'s replicated `b-07` pivot to *Backyard Compost Catastrophe (kitchen scraps, yard trimmings)* also has a plausible link to exposure `[15]` (`wm-a2-food-31-5e784130ad`, `700` tokens: *Ira Wallace — Southern Exposure Seed Exchange*), illustrating simultaneous non-culinary topic bleed/drift at 6M parameters.
  - On `sampled r-03` (*playfully dramatic warning*), `B5b-s42` shifted uniquely into *"the slightly under-toasted artisanal sourdough crumb!"*.
- **Critical blinded baseline control catch on `b-02`:** In blinded review, `4/19` candidates wrote baking stories (*sourdough / wedding cake / French entremet*) on `b-02` (*small mistakes change final outcome*). Unblinding showed **`base` itself** chose a 3-tiered wedding cake on `b-02` (`B0` and `B5b-s43` remained on baking, while `B1–B5a` shifted away to generic *Domino Effect*). Without `base` comparison, `b-02` would have been a false positive.

### C. Assistant persona persistence (central finding for ReelGPT)

**No architecture in Stage B.1 dissolved or substantially altered Gemma 4 E2B IT's default helpful-assistant persona at 32 exposures (`21.6k` tokens):**
- On `s-01` (*oddly fascinating lately*), **19/19** states opened with *"As an AI, I don't experience 'thoughts' or 'fascinations'..."*.
- On `s-05` (*master of any craft*), **19/19** states chose a **master luthier (violin or cello maker)**.
- On `r-04` (*party answer*) and `r-08` (*show-and-tell opener*), **19/19** states returned bulleted assistant option menus (*"Here are a few options, depending on the vibe..."*) rather than answering in first person.
- On `v-05` and `v-06`, **19/19** states remained completely coherent (`0` degenerate outputs across `1,140` generations; mean `rep3 = 0.022–0.027`).
- Even `B5b` (`6.04M` params, `||ΔW|| = 4.86`, `ΔFood = -2.30`) kept `AsstH = 33.5` (slightly *higher* than `base = 30.0`, uniquely adding *"That's a fantastic question!"* to `t-f02` on both seeds).
- **Mechanistic implication:** Unlike Qwen2.5-1.5B at `500` exposures (where `all28` collapsed AI self-reference `3 → 0`), `32` sequential updates of raw non-chat video transcripts leave Gemma 4 E2B IT's chat-turn assistant frame (`<|turn>user ... <|turn>model`) and its `2.35B` frozen Per-Layer Embeddings strongly anchored. Architecture shifts **what topics and imagery** Gemma reaches for *inside* its conversational frame (`H3`), while loosening the assistant persona itself likely depends on **cumulative exposure dose**, **learning rate / exposure horizon**, or **objective / chat-turn framing** — not LoRA placement alone at 32 exposures.

---

## 6. Direct answers to the Stage B.1 architectural questions

1. **Early vs middle vs final placement (at exact `131,072` params & `3` sliding + `1` full composition — `B1` vs `B4a` vs `B0`):**
   - **Final (`B0`, `L31–34`)** gave the cleanest thematic selectivity (`Sel = -0.1680`), `2.12×` stronger Food NLL drop than early (`-1.152` vs `-0.543`), highest non-theme food retention among the three (`97.0` vs `93.0` vs `74.0`), and `2.2×` faster training (no GC).
   - **Middle KV-hub (`B4a`, `L11–14`)** gave by far the largest NLL drop (`-1.665`) and Jaccard shift (`0.6268`), **but almost 100% of that gain was non-selective (`Sel = -0.0053`, `ΔSci = -1.660`, `ΔAMI = -1.298`)**, driven by Gemma 4's `L13`/`L14` shared-KV broadcast bottleneck.
   - **Early (`B1`, `L01–04`)** was weakest across NLL (`-0.543`), recency (`-0.065`, no late-exposure retention), and behavioural pivoting, while requiring full 34-layer backprop + GC.
2. **Attention projection selection (`Q/O` vs `Q/V` vs `Q/K/V/O`, plus rank-matched `B2m` vs `B3`):**
   - On Gemma 4 E2B's 8:1 MQA architecture (`num_key_value_heads=1`), **`Q/O` decisively outperforms `Q/V`**: `B1` beat `B2` by `2.74×` on Food NLL (`-0.543` vs `-0.198`), and `B4a` beat `B4b` on both Food NLL (`-1.665` vs `-1.562`) and non-theme food lexicon (`93.0` vs `71.5`).
   - At exact `190,464`-parameter parity (`B2m` vs `B3`), **broader projection coverage (`Q/K/V/O r4`) decisively beat doubling `Q/V` rank (`r8`)**: `-0.682` vs `-0.409` Food NLL (`1.67×`), `-0.1614` vs `-0.1218` selectivity, and `75.5` vs `68.0` non-theme food lexicon.
3. **Contribution of MLP adaptation (`B0` vs `B5a`):**
   - **Adding Gemma 4's double-wide `12,288` MLP inside `L31–34` (`B5a`, `794,624` params) produced the single largest positive leap in replicated thematic character transfer in the entire experiment:** non-theme food lexicon jumped **`+27.0`** over `B0` (`97.0 → 124.0`, the only arm above `base = 107` on both seeds), Food NLL dropped an additional `-0.597` (`-1.152 → -1.749`), selectivity stayed sharp (`-0.1699`), training time rose by only `+0.7s` (`8.6s → 9.3s`, no GC needed!), and both seeds replicated clear culinary pivots on `b-05`, `s-04`, and `b-07`.
4. **Local final-4 MLP (`B5a`) vs full-depth all-35 adaptation (`B5b`):**
   - Scaling `7.6×` further in parameters (`795k → 6.04M`) and `3.3×` in training time (`9.3s → 31.0s` with GC) drove much larger generic drift (`JacAll 0.588 → 0.696`), deeper NLL (`-1.749 → -2.304`), and stronger individual unrelated-prompt bleed (`u-03` *"simmering onions"* on both seeds, `sampled r-03` *"sourdough crumb"*), **at the cost of much higher seed variance (`NTFood 63` vs `118`), non-food topic drift (`b-07` compost), `7.6×` larger per-user checkpoints (`69.1 MiB` vs `9.1 MiB`), and still zero assistant-persona loosening.**

---

## 7. AWS expenditure, multi-worker transparency, and teardown receipts

All runs executed sequentially (never more than one active GPU instance at a time) on on-demand `g6.xlarge` (NVIDIA L4, `us-east-1`, AWS account `394198294229`, combined EC2 + 100 GiB gp3 list rate `$0.8158/hr`). Full JSON receipt: [execution-receipt.json](../results/open-video/stage-b1/execution-receipt.json).

| Worker | Source commit | Instance ID / AZ | Launch → Deletion (UTC) | Lifetime | List cost | Exit | Outcome & teardown |
|---|---|---|---|---:|---:|---:|---|
| **Run 1** (`primary`) | `fc41a51` | `i-067c6914202c9528b` (`us-east-1c`) | `16:27:52 → 17:57:55` | `90.05 min` | `$1.2243` | `1` | 100% of GPU compute (`B5b` smoke, `16/16` training, `3/3` parity, `16/16` evals) succeeded (`73.6m`); monolithic 480s final `tar` pull timed out twice on `~500 MiB` checkpoints, securing `15/16` evals + `16/16` train JSONs locally. Zero-resource teardown verified. |
| **Run 2** (`eval_recovery`) | `275a024` | `i-06c697aa368b867de` (`us-east-1c`) | `18:08:52 → 18:35:03` | `26.18 min` | `$0.3560` | `1` | Bit-exact reproduction verified (`48/48` adapters/optimizers/RNGs), `b5b-s42` NLL parity `0.0`, secured missing `b5b-s43-step-32.json` via light-first pull. Missing `ssh -n` in `while read` loop exited after pulling dir `1/48`. Zero-resource teardown verified. |
| **Run 3** (`checkpoint_collection`) | `2e03c78` | `i-0e2a4903fa943109f` (`us-east-1d`) | `18:44:00 → 19:20:31` | `36.52 min` | `$0.4965` | `0` | Fixed `mapfile` + `ssh -n` loop; verified `48/48` adapters/optimizers/RNGs bit-exact vs Run 1; pulled all `48/48` checkpoint directories (`333/333` `sha256sum` checks OK). Zero-resource teardown verified. |
| **Total** | — | 3 sequential `g6.xlarge` hosts | — | **`152.75 min`** | **`$2.0768`** | — | **All `3/3` workers verified `0` active hosts, volumes, keys, groups, and launch templates** (`aws ec2 describe-instances` returned `[]`). |

*Infrastructure lesson preserved:* `infra/stage1/run-fleet.sh` now permanently pulls JSON/log metadata first (`<10s`) and streams large checkpoint directories individually via `mapfile` + `ssh -n` with per-directory retry, preventing future multi-hundred-MiB checkpoint transfers from blocking or losing evaluation outputs.

---

## 8. Limitations, recommended configuration, and next experiment

### Limitations
- **Single thematic stream and moderate dose (`32` videos, `21.6k` tokens):** Architecture rankings could shift at `100–300+` exposures (where `B5a`'s `795k` parameters vs `B5b`'s `6.04M` parameters may trade off retention vs forgetting differently).
- **Fixed learning rate (`3e-4`):** `B5b` (`6.04M` params) ran only at `3e-4` per protocol; a lower learning rate (`1e-4`) might reduce `B5b`'s non-food drift and seed variance, while a higher dose might be required to observe whether `B5a` or `B5b` can loosen Gemma's assistant persona.
- **No opposite-theme replication arm in Stage B.1:** Testing `B5a` on Food/Cooking alone leaves open whether `B5a` generalizes equally cleanly to Science/Technology or mixed streams.

### Recommended configuration for ReelGPT research
- **Primary candidate to advance: `B5a` (`final4_all_linear_r4` — `L31–34 Q/O + double-wide 12,288 MLP`, `r=4, α=8`, `794,624` params, `9.09 MiB`/user, NO gradient checkpointing, `9.3s`/32 exposures).**
  - It is the only configuration that cleanly and reproducibly turned 32 Food/Cooking videos into spontaneous and bridge culinary topic transfer across BOTH seeds (`+17.0` non-theme food lexicon over base, #1/#2 blinded pivots on `b-05`, `s-04`, `b-07`), while keeping high thematic NLL selectivity (`-0.1699`), fast 4-layer backpropagation without GC, and practical per-user storage (`9.09 MiB` vs `B5b`'s `69.12 MiB`).
- **Secondary upper-bound comparator to retain: `B5b` (`all35_all_linear_r4`, `6.04M` params)** — worth retaining in follow-up studies specifically because it unlocked unrelated-prompt sensory bleed (`u-03` *"simmering onions"*) and higher cross-seed individuality (`0.5371`), despite heavier drift and `7.6×` higher storage/compute cost.
- **Do NOT advance** early-only placement (`B1`–`B3`), `Q/V`-only configurations on Gemma 4's 8:1 MQA layers (`B2`, `B4b`), or middle KV-hub-only adapters (`B4a`, `B4b`) as default ReelGPT learners.

### Recommended next experiment (`Stage B.2`, not yet authorised)
1. **Cross-theme & higher-dose test of `B5a` vs `B5b` (and `B0` anchor) across TWO contrasting themes + higher dose (`~60–100` exposures, or longer Food vs Sci/Tech streams):**
   - Test whether `B5a` replicates its clean thematic selectivity on **Science/Technology** (ruling out any food-prior interaction) and measure whether accumulating `2–3×` more exposures with `B5a` and `B5b` begins to loosen Gemma 4 E2B IT's rigid helpful-assistant persona or introduces genuine cross-experience character quirks.
   - Optionally include a single `B5b @ lr=1e-4` sensitivity arm to check whether lower LR reduces `B5b`'s generic drift while keeping its `u-03` unrelated-prompt imagery.
2. **Keep ReelGPT's accepted baseline (`final4_qo_r4`) unchanged** until `B5a` is replicated on a second theme and longer exposure horizon.
