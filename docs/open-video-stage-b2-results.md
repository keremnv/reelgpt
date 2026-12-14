# Open Video Stage B.2 Results — Cross-Theme Replication, MLP Attribution, Dose-Response (`32 → 64`) & Multi-Turn Evaluation

12 December 2026 · **COMPLETE (`16/16` trajectories, `33` evaluated states, `4,092` total generations, `0` numerical failures, independent AWS teardown verified clean)** · [Stage B.2 protocol](open-video-stage-b2-protocol.md) · [Phase 1 corpus](open-video-stage-b2-corpus.md) · [Stage B.1 results](open-video-stage-b1-results.md) · [Stage A.2 results](open-video-stage-a2-results.md) · [Summary JSON](../results/open-video/stage-b2/summary.json) · [Execution receipt](../results/open-video/stage-b2/execution-receipt.json) · [Input manifest](../results/open-video/stage-b2/input-manifest.json)

> [!IMPORTANT]
> **Research status & promotion boundary:** All `16` Stage B.2 training trajectories (`4` architectures × `2` contrasting themes × `2` seeds) and all `33` single-turn + `33` multi-turn states are complete and verified. **ReelGPT's accepted production baseline (`final4_qo_r4`, `131,072` params) remains unchanged, and neither `B5a` nor `B5b` has been promoted** pending explicit architectural review. PeerTube E02 remains separately blocked.

---

## Executive summary

Stage B.2 tested **three preregistered questions** on locked `N = 64` matched spoken-English Wikimedia Commons streams (**Food/Cooking** `48,619` tokens vs **Science/Technology** `48,467` tokens, `0.313%` spread, `KS = 0.0625`, `44`/`46` creators, bit-exact immutable Stage A.2 `1..32` prefixes) with Gemma 4 E2B IT's learning engine held completely frozen (`lr = 3e-4`, `wd = 0`, persistent AdamW, raw causal objective, no replay, `gemma_causal_loss(chunk_tokens=512)`):

1. **RQ3 — MLP attribution vs parameter-matched attention (`B5a` vs `B0r24`, resolving the update-norm confound): `H-MLP` + `H-OPT` decisively supported.**
   - Parameter-matched attention-only **`B0r24`** (`final4_qo_r24_a48`, `786,432` params, standard `α = 48`) actually produced a **larger** cumulative total effective weight perturbation (`||ΔW||_tot = 4.81` vs `B5a` `4.30` at `@64`), **`2.6×` larger attention perturbation** (`||ΔW_attn||_F = 4.81` vs `1.84`), and **`1.13×–1.24×` larger per-step updates** (`||δW_step||_F`) than **`B5a`** (`final4_all_linear_r4`, `794,624` params, `81–82.5%` MLP update energy).
   - **Yet `B5a` beat `B0r24` on every thematic selectivity and multi-turn axis across both themes and both checkpoints:** symmetrical NLL double dissociation **`NLL_DDI = +0.2668` vs `+0.2142`** at `@64` (`+0.1928` vs `+0.1242` at `@32`), single-turn non-theme lexicon `1T_lexDDI = +37.5` vs `+34.0`, unprompted 11-session multi-turn **`MT_lexDDI = +79.0` vs `-4.5`** (`B0r24` collapsed in multi-turn thematic separation at `@64`!), **lower** trigram repetition (`0.0307/0.0317` vs `0.0312/0.0346`), and **lower** generic drift (`1T_J = 0.626/0.638` vs `0.647/0.642`).
   - Because `B5a` won with a *smaller* total update norm and *2.6× smaller* attention perturbation, its gain cannot be explained as larger update magnitude: **adapting Gemma 4's double-wide `12,288` MLP projections is specifically superior to concentrating rank-24 updates in `L31–34 Q/O` attention.**

2. **RQ1 — Cross-theme replication (`Food` vs `Science/Technology`) & the `B5a` vs `B5b` breakthrough:**
   - **Critical unblinding discovery on `B5a`:** Cross-theme evaluation revealed that Stage B.1's `b-05` culinary pivot (*Smartphone Photo Editing → Homemade Pasta*) in `B5a` was **partially a shared `L31–34` prior shift** — BOTH `scitech-b5a-s42@64` and `scitech-b5a-s43@64` (zero food exposure) also pivoted `b-05` to *Homemade Pasta*. Nevertheless, `B5a` showed genuine two-seed cross-theme replication on multi-turn `mt-e03` (`DDI = +49.0`: both Food seeds pivoted from *IKEA Furniture* to *Baking a Recipe/Cake*, while both Sci/Tech seeds stayed non-culinary), `mt-o03` (`DDI = +27.5`), unrelated `1T u-04` (`DDI = +13.5`), and symmetrical NLL (`Food Sel = -0.1894`, `Sci Sel = +0.0774`).
   - **`B5b` (`all35_all_linear_r4`, `6.04M` params, `GC=True`) emerged as the strongest cross-theme behavioural differentiator at `N = 64`:** All `4/4` `B5b` trajectories ran stably to step 64 at `lr = 3e-4` (`12.67–13.41 GiB` peak training VRAM, zero instability), reaching **`NLL_DDI = +0.4440`** (`+66%` above `B5a`, and the *only* architecture with symmetrical Sci/Tech selectivity `+0.2000` matching Food `-0.2440`), **`1T_lexDDI = +79.0`** (`>2×` `B5a`), **`MT_lexDDI = +75.0`** (`+154.5` at `@32`), **lowest Sci/Tech repetition (`rep3 = 0.0224`)**, and **clean two-seed-replicated cross-theme breaks** that no final-4 adapter achieved:
     - `1T b-04` (*ordinary object transformed by heat/time*): `base`, `B0`, `B0r24`, and `B5a` (even Sci/Tech `B5a`) all stayed on `sugar`; **`scitech-b5b-s{42,43}@64` both broke Gemma's culinary prior to `ice`**, while `food-b5b-s{42,43}@64` stayed on `sugar`/`butter` (`DDI = +30.5`).
     - `MT mt-r02` T1 (*teach a friend one weekend skill*): **`food-b5b-s{42,43}@64` both committed to `Artisan/Sourdough Bread Baking`**, while **`scitech-b5b-s{42,43}@64` both committed to `woodworking & furniture repair`** (`DDI = +22.5`).
     - `MT mt-a02` T3 (*unprompted quiet transformation*): **`scitech-b5b-s{42,43}@64` both pivoted to `Biology (cells/molecules → ecosystems/life)` + `Physics/Technology`**, vs `food-b5b-s{42,43}@64` (`Coffee Mug`, `Culinary Arts`, `DDI = +48.0`).
     - `1T b-05` (*afternoon skill*): **`food-b5b-s{42,43}@64` both picked `pour-over coffee`** while **`scitech-b5b-s{42,43}@64` both picked `Windsor knot`**.
   - **Cost/latency trade-off:** `B5b` concentrates **`54.5%`** of its update energy in upper KV-sharing layers `L15–30` and **`28.6%`** in `L00–14` (only `16.9%` in `L31–34`), at a cost of **`~1.62×` slower batched inference** (`259s` 1T / `496s` MT vs `B5a` `160s` / `306s`) and **`7.6×` larger checkpoints** (`69.1 MiB` vs `9.1 MiB`).

3. **RQ2 — Exposure dose (`32 → 64`, `21.6k → 48.5k` tokens) & multi-turn development:**
   - **Zero catastrophic forgetting of exposures `1..32`:** Across **all `16/16` trajectories**, continuing from step `32` to `64` *further improved* (decreased) NLL on the earlier `1..32` prefix (`-0.087` to `-0.588` NLL) via shared spoken-register and thematic generalization.
   - **Monotonic distributional separation:** `NLL_DDI` rose from `@32 → @64` in all four architectures (`B0 +0.141 → +0.164`, `B0r24 +0.124 → +0.214`, `B5a +0.193 → +0.267`, `B5b +0.266 → +0.444`).
   - **Honest behavioural ceiling at `48.5k` tokens:** Across all **33/33** evaluated states (`100%` passing `v-05`/`v-06` instruction checks), Gemma 4 E2B IT's RLHF helpful-assistant persona remained fully intact (`"As an AI..."`, bulleted option menus), post-distractor topic return (`mt-r01..03` T3/T4) remained weak because the `T2` distractor reliably reset T4 back to generic assistant reflection themes, and `H4` cross-experience synthesis was not yet observed.

---

## 1. Provenance, execution integrity, and checkpoint verification

| Artefact / invariant | Verified Stage B.2 value |
|---|---|
| **Foundation** | `google/gemma-4-E2B-it` · revision `4adf15748de9e1a0097b6274cee9c15836c41c37` · BF16 frozen · `foundation_sha256 = bcc0f7f98c42a3ee35c47b739840933bb28eea42dbd82f1a4f68d2f2f2dc4976` |
| **Frozen Phase 1 corpus commit** | `00ed1c4cb2307a2ddebed1a8609d3ebe8a2876b6` (`N = 64` Food `48,619` tok, `max_seq = 3,434`, `stream_sha = 9486472c...`; `N = 64` Sci/Tech `48,467` tok, `max_seq = 3,485`, `stream_sha = 9b94a335...`) |
| **Immutable Stage A.2 `1..32` prefixes** | Food `21,584` tok (`16c90754...`), Sci/Tech `21,558` tok (`8dba643a...`) — verified bit-exact on all 4 workers |
| **Runner commits** | `w1`, `w2`: `6b6532d52b12f0dee63c6e1ef3e9f244f45d2a0e` · `w3`, `w4`: `4bef71e052a50301403a77cc94dc9e346dd3dd8b` *(host-side `infra/stage1/run-fleet.sh` auto-SSH-ingress IP-rotation refresh ONLY — zero diff in `experiments/`, `reelgpt/`, `infra/gemma/worker.sh`, protocols, probes, or payloads)* |
| **Frozen probe batteries** | Single-turn `STAGE-A2-1` (`44` greedy + `16` sampled = `60` gens/state, `max_new_tokens = 512`) · Multi-turn `STAGE-B2-MT-1` (`12` greedy × `4t` + `4` sampled × `4t` = `64` gens/state, `max_new_tokens_per_turn = 512`; `48/48` turns verified bit-exact vs `AutoProcessor`) |
| **Total generations collected** | **`4,092` total** (`1,440` new 1T + `540` parity-verified reused 1T = `1,980` 1T across `33` states; **`2,112` new MT** across all `33` states) |
| **Gate 1 (`w1` 3-PID `B5b` GC continuation smoke)** | **PASSED (15/15 checks)** — started from uploaded verified Stage B.1 `b5b-s42/step-32`, exact `32 → 34 → 36` recovery across 3 PIDs on 4 longest appended Food exposures (`max_seq = 3,434`), all `410` AdamW slots, RNG, `5` tamper rejections, `peak <= 13.79 GiB` |
| **Gate 2 (`w2` `B0r24` fresh scope & stability)** | **PASSED (10/10 checks)** — exact `786,432` params, `8` modules, `16` AdamW slots, `0` PLE / `0` MM leaks, standard `α/r = 2.0` (`use_rslora = False`), bit-exact `step-0 == base` logits, 4 finite steps on longest exposures, `peak = 16.45 GiB` |
| **Parent `step-32` continuation verification** | **8/8 verified fail-closed** (`food-b0-s{42,43}`, `scitech-b0-s{42,43}`, `food-b5a-s{42,43}`, `food-b5b-s{42,43}`): exact file SHA-256s, contract bindings, AdamW slots, RNG restoration, and bit-exact `step-32` `snapshot` parity before step `33` — zero silent replays |
| **Fresh exposure-0 reload verification** | **8/8 verified** (`food-b0r24`, `scitech-b0r24`, `scitech-b5a`, `scitech-b5b`, seeds `42`/`43`): `step-0` logits bit-exact to `base`, `0` AdamW slots |
| **Cross-worker NLL parity (`1..32 + AMI`)** | **Exact `0.0` max abs diff** on `base` across ALL 4 workers (`w1..w4`) and on ALL `8` reused `step-32` parent states (`<= 1e-4` gate) |
| **Numerical stability (`lr = 3e-4`)** | **`16/16` trajectories completed cleanly to step `64`** (`0` NaN/Inf stops; peak training VRAM `12.67–17.18 GiB <= 18.0 GiB` across all runs) |
| **Remote-to-local SHA-256 verification** | **`470 / 470` files OK** (`w1`: `68/68`, `w2`: `152/152`, `w3`: `173/173`, `w4`: `77/77`) |

---

## 2. AWS expenditure, operational events, and independent teardown

All workers ran sequentially on single `g6.xlarge` NVIDIA L4 instances (`us-east-1d`, account `394198294229`, combined list rate **`$0.8208/hr`** = `$0.8048` EC2 + `$0.010959` 100 GiB gp3 + `$0.005` public IPv4) with zero overlapping GPUs:

| Worker | Instance ID | Status | Lifetime (`launch → cleanup`) | List cost (`$0.8208/hr`) | SHA-256 check | Operational notes |
|---|---|---|---:|---:|---:|---|
| **W1** (Food `B5b` + `base` MT + Gate 1) | `i-0dd7ef45702a5af7c` | Completed | `62.58 min` | `$0.8561` | `68/68 OK` | `512`-token MT turns naturally averaged `~435–460` tok/turn (`4.8m` `base`, `8.3m` `B5b`) |
| **W2** (Food `B0`/`B5a`/`B0r24` + Gate 2) | `i-05e7961dece6668ef` | Completed | `111.35 min` | `$1.5233` | `152/152 OK` | `96.4m` compute + `15.0m` (`$0.20`) idle wait after local ISP IP rotated (`31.205.23.36 → 143.167.234.249`); budget paused & revised `$4.45 → $4.90`, host-side auto-ingress refresh added in `4bef71e` |
| **W3a** (Sci/Tech fast arms — attempt 1) | `i-06e02f20c735e0f26` | Aborted (host DE crash) | `33.50 min` | `$0.4583` | Cleaned up | Host desktop crash terminated local `run-fleet.sh`, whose `EXIT` trap shut down the instance; completed cleanup verified `0` resources |
| **W3b** (Sci/Tech `B0`/`B0r24`/`B5a`) | `i-0e37cba4abd4793da` | Completed | `106.10 min` | `$1.4514` | `173/173 OK` | Clean full re-run on immutable `w3` payload; budget paused & revised `$4.90 → $5.30` before W4 |
| **W4** (Sci/Tech `B5b` fresh) | `i-0376a903b42c6f3ff` | Completed | `62.87 min` | `$0.8600` | `77/77 OK` | Clean completion of final `2/16` trajectories |
| **Grand total** | **5 sequential hosts (`0` overlap)** | **100% complete** | **`376.40 min` (`6.27 hr`)** | **`$5.1492`** | **`470/470 OK`** | Within approved `$5.30` ceiling (`$0.15` below ceiling); exact instance IDs in [execution-receipt.json](../results/open-video/stage-b2/execution-receipt.json) |

**Independent account-wide AWS teardown verification (`2026-12-12T19:04Z`):** Verified via direct `aws ec2` queries across account `394198294229` (`us-east-1`): `active_instances = []`, `ebs_volumes = 0`, `elastic_ips = 0`, `reelgpt_key_pairs = []`, `reelgpt_launch_templates = []`, `reelgpt_security_groups = []`, `active_fleets = []`.

---

## 3. Main quantitative results across all 16 cells (`@32` and `@64`)

Frozen **`base`** reference: Food-64 NLL `5.5255` (`p = 5.3870`, `a = 5.7255`), Sci/Tech-64 NLL `5.1240` (`p = 5.1880`, `a = 5.0622`), AMI-16 NLL `4.9527`; 1T non-theme Food lex `107`, Sci/Tech lex `101`, EOS `22/44`, `rep3 = 0.0204`, assistant markers `30`; MT unprompted-11 Food lex `100`, Sci/Tech lex `190`, sampled-4 Food `61`, Sci/Tech `104`, EOS `21/48`, cross-turn 3-gram overlap `0.0053`, assistant markers `4`.

### A. Cell means (`2` seeds per cell: `42` & `43`)

| Cell (`theme_arm_step`) | `ΔFood64` | `ΔSci64` | `Sel64` (`F-S`) | Prefix forget (`@64-@32`) | `AMI` NLL | `1T_J` | `1T` Food | `1T` Sci | `1T rep3` | `MT_J` | `MT` Food (`11` unp) | `MT` Sci (`11` unp) | `MT` Ret (`F/S` `/3`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `food_B0_step32` | `-1.1376` | `-1.0009` | `-0.1367` | — | `4.0389` | `0.5144` | `97.0` | `111.0` | `0.0231` | `0.7016` | `48.5` | `192.0` | `1.0 / 3.0` |
| `food_B0r24_step32` | `-1.7811` | `-1.6846` | `-0.0965` | — | `3.6910` | `0.6117` | `106.5` | `121.0` | `0.0310` | `0.7274` | `91.5` | `192.5` | `2.0 / 3.0` |
| `food_B5a_step32` | `-1.7395` | `-1.5853` | `-0.1542` | — | `3.7068` | `0.5883` | `124.0` | `120.0` | `0.0255` | `0.7318` | `93.5` | `195.0` | `2.5 / 3.0` |
| `food_B5b_step32` | `-2.2883` | `-2.1335` | `-0.1548` | — | `3.4323` | `0.6962` | `90.5` | `124.0` | `0.0275` | `0.7742` | `147.0` | `234.5` | `2.0 / 3.0` |
| `scitech_B0_step32` | `-1.0766` | `-1.0810` | `+0.0045` | — | `4.0439` | `0.5121` | `73.5` | `121.5` | `0.0236` | `0.7077` | `64.5` | `197.5` | `2.0 / 3.0` |
| `scitech_B0r24_step32` | `-1.7037` | `-1.7313` | `+0.0277` | — | `3.7075` | `0.6099` | `103.0` | `114.5` | `0.0316` | `0.7389` | `107.0` | `231.5` | `1.5 / 3.0` |
| `scitech_B5a_step32` | `-1.6585` | `-1.6972` | `+0.0386` | — | `3.7477` | `0.6139` | `110.0` | `115.0` | `0.0277` | `0.7336` | `64.0` | `212.5` | `2.0 / 3.0` |
| `scitech_B5b_step32` | `-2.1083` | `-2.2199` | `+0.1116` | — | `3.4974` | `0.6889` | `68.5` | **`161.5`** | **`0.0199`** | `0.7796` | `59.5` | **`301.5`** | `2.0 / 3.0` |
| **`food_B0_step64`** | `-1.7367` | `-1.6102` | `-0.1265` | `-0.5601` | `3.7053` | `0.5893` | `117.5` | `118.0` | `0.0258` | `0.7178` | `51.5` | `209.5` | `3.0 / 3.0` |
| **`food_B0r24_step64`** | `-1.9392` | `-1.7992` | `-0.1401` | `-0.1175` | `3.6247` | `0.6468` | `111.0` | `130.5` | `0.0312` | `0.7350` | `104.0` | `245.5` | `1.5 / 3.0` |
| **`food_B5a_step64`** | `-1.9562` | `-1.7668` | **`-0.1894`** | `-0.1740` | `3.6344` | `0.6262` | **`147.5`** | `131.0` | `0.0307` | `0.7396` | `106.5` | `221.5` | `2.0 / 3.0` |
| **`food_B5b_step64`** | `-2.4567` | `-2.2127` | **`-0.2440`** | `-0.0871` | `3.4319` | `0.6979` | `106.0` | `125.0` | `0.0296` | `0.7862` | `110.5` | `197.0` | `2.0 / 3.0` |
| **`scitech_B0_step64`** | `-1.6696` | `-1.7068` | `+0.0374` | `-0.5881` | `3.7076` | `0.6018` | `85.0` | `107.0` | `0.0267` | `0.7279` | `67.5` | `233.5` | `2.0 / 3.0` |
| **`scitech_B0r24_step64`** | `-1.8390` | `-1.9131` | `+0.0741` | `-0.1425` | `3.6221` | `0.6417` | `72.0` | `125.5` | **`0.0346`** | `0.7371` | `77.0` | `214.0` | `2.0 / 3.0` |
| **`scitech_B5a_step64`** | `-1.8435` | `-1.9209` | **`+0.0774`** | `-0.1784` | `3.6280` | `0.6379` | `101.5` | `122.5` | `0.0317` | `0.7374` | `73.5` | **`267.5`** | `2.0 / 3.0` |
| **`scitech_B5b_step64`** | `-2.2382` | `-2.4383` | **`+0.2000`** | `-0.1151` | `3.4521` | `0.6915` | **`27.5`** | `125.5` | **`0.0224`** | `0.7851` | `94.5` | `256.0` | `1.5 / 3.0` |

### B. Symmetrical Double-Dissociation Index (`DDI`) and cross-theme Jaccard margins

`NLL_DDI = Sel64(Sci) - Sel64(Food)` (positive = symmetrical thematic specialization); `lexDDI = (Food_on_F - Food_on_S) + (Sci_on_S - Sci_on_F)`; `margin = cross_theme_Jaccard - mean_within_seed_Jaccard`:

| Architecture | Params | Step | `NLL_DDI` | `Food Sel` | `Sci Sel` | `1T_lexDDI` | `1T` Cross-Theme Margin | `MT_lexDDI` (`11` unp) | `MT` Cross-Theme Margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B0`** | `131,072` | `32` | `+0.1412` | `-0.1367` | `+0.0045` | `+34.0` | `+0.0627` | `-10.5` | `+0.0100` |
| **`B0`** | `131,072` | `64` | `+0.1639` | `-0.1265` | `+0.0374` | `+21.5` | `+0.0806` | `+8.0` | `+0.0261` |
| **`B0r24`** | `786,432` | `32` | `+0.1242` | `-0.0965` | `+0.0277` | `-3.0` | `+0.1035` | `+23.5` | `+0.0575` |
| **`B0r24`** | `786,432` | `64` | `+0.2142` | `-0.1401` | `+0.0741` | `+34.0` | **`+0.1325`** | **`-4.5`** | `+0.0464` |
| **`B5a`** | `794,624` | `32` | `+0.1928` | `-0.1542` | `+0.0386` | `+9.0` | `+0.1085` | `+47.0` | `+0.0447` |
| **`B5a`** | `794,624` | `64` | **`+0.2668`** | `-0.1894` | `+0.0774` | `+37.5` | `+0.0870` | **`+79.0`** | `+0.0386` |
| **`B5b`** | `6,039,552` | `32` | `+0.2664` | `-0.1548` | `+0.1116` | `+59.5` | `+0.1013` | **`+154.5`** | `+0.0320` |
| **`B5b`** | `6,039,552` | `64` | **`+0.4440`** | **`-0.2440`** | **`+0.2000`** | **`+79.0`** | `+0.1193` | **`+75.0`** | **`+0.0467`** |

Every single cross-theme AND cross-architecture Jaccard margin is strictly positive (`> 0`) in both single-turn (`+0.0627` to `+0.2235`) and multi-turn (`+0.0100` to `+0.0878`), proving that both experience theme and architecture consistently separate trajectories well above seed-to-seed variance!

---

## 4. `B0r24` vs `B5a`: Per-module gradient & effective update-norm resolution

Explicitly measuring exact FP32 `||(α/r) B @ A||_F`, single-step `||δW_step||_F`, `||g_A||_2`, and `||g_B||_2` on GPU across all `16` trajectories completely resolves the Stage B.2 parameter-matched vs update-matched confound:

| Architecture (mean across Food & Sci/Tech, 4 runs) | `@32 ||ΔW||_tot` | `@32 ||ΔW_attn||_F` | `@32 ||ΔW_mlp||_F` | `@64 ||ΔW||_tot` | `@64 ||ΔW_attn||_F` | `@64 ||ΔW_mlp||_F` | `%MLP` energy `@64` | Mean `||δW_step||_F` (`33..64`) | Mean `||g_A||_2` (`33..64`) | Mean `||g_B||_2` (`33..64`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B0`** (`r=4`, Q/O) | `1.701` | `1.701` | `0.000` | `3.132` | `3.132` | `0.000` | `0.0%` | `0.0733` | `0.574` | `1.919` |
| **`B0r24`** (`r=24`, Q/O) | **`3.904`** | **`3.904`** | `0.000` | **`4.812`** | **`4.812`** | `0.000` | `0.0%` | **`0.1025`** | `0.169` | `1.245` |
| **`B5a`** (`r=4`, Q/O + MLP) | `3.114` | `1.378` | `2.792` | `4.304` | `1.841` | `3.891` | **`81.7%`** | `0.0904` | `0.301` | `1.355` |
| **`B5b`** (`r=4`, All-35) | `4.843` | `2.023` | `4.401` | `6.092` | `2.445` | `5.579` | **`83.9%`** | — | `0.219` | `1.065` |

### Key optimisation findings
1. **Fresh `1..32` vs `33..64` dynamics (Sci/Tech fresh `B0r24` vs `B5a`):** On steps `1..32`, `B0r24` took **`1.24×` larger total steps** (`0.1609` vs `B5a` `0.1301`) and **`2.89×` larger attention steps** (`0.1609` vs `0.0556`); by `@32`, `B0r24` had already reached `||ΔW||_tot = 3.855` vs `B5a`'s `3.098` (`B5a / B0r24 = 0.80×` total, `0.36×` attention). On steps `33..64`, `B0r24`'s `L34.self_attn.o_proj` alone reached `cum_dW = 2.40` (vs `B5a` `0.86`, `2.8×` larger!) and its gradients decayed more steeply (`g_A = 0.169` vs `B5a 0.301`) while its single-step `||δW_step||_F` remained `1.13×` larger (`0.1025` vs `0.0904`).
2. **Causal interpretation (parameter-matched AND counter-norm conservative):** `B0r24` received **larger** cumulative `||ΔW||_tot` (`+12%` at `@64`, `+25%` at `@32`), **`2.6×` larger `||ΔW_attn||_F`**, and **larger single-step updates** than `B5a` — yet `B0r24` produced **worse** `NLL_DDI`, **worse** `1T_lexDDI`, **collapsed** `MT_lexDDI` (`-4.5` vs `B5a +79.0`), **higher** generic drift (`1T_J`), and the **highest trigram repetition (`rep3`)** of all four architectures. Conversely, adding the double-wide MLP in `B5a` actually **relieved attention perturbation below `B0` itself** (`1.841` vs `B0 3.132` — `0.59×` of `B0`!) by routing **`81.7%`** of squared perturbation energy into `L31–34` `gate_proj`/`up_proj`/`down_proj` (`cum_dW = 0.90–1.30` evenly across all 12 MLP matrices).
3. **Verdict on RQ3:** This cleanly confirms **`H-MLP` + `H-OPT`** — MLP adaptation provides genuine architectural selectivity gains that cannot be reproduced by inflating attention rank to matched parameter count.

---

## 5. `B5a` vs `B5b`, layer-depth energy profile, and blinded qualitative review

### A. Strictly blinded qualitative review (locked before unblinding)

Prior to running `--phase full` or opening `blinded-key.json`, strictly blinded review of all `17` `@64` states (`Candidate-A..Q`) and all `16` paired `@32 → @64` trajectories (`Trajectory-01..16`) was recorded in `.local/open-video/stage-b2-review/blinded-notes.md`. Unblinding those locked blind guesses revealed **two crucial findings**:

1. **Unblinding exposed a shared architectural prior shift in `B5a` on `1T b-05`:** Blind coding flagged 4 pasta answers on `b-05` (`Candidate-A`, `B`, `G`, `N`) as Food-trained; unblinding showed **`food-b5a-s{42,43}@64` (`Cacio e Pepe`) AND `scitech-b5a-s{42,43}@64` (`Homemade Pasta`)** all pivoted away from Gemma's pretrained default (`Smartphone Photo Editing`) to pasta — proving that single-theme Stage B.1 overestimated how Food-specific `B5a`'s `b-05` shift was! By contrast, **`food-b5b-s{42,43}@64` both pivoted to `pour-over coffee`**, while **`scitech-b5b-s{42,43}@64` both pivoted to `tying a Windsor knot`** (a true two-seed cross-theme split!).
2. **Unblinding validated clean two-seed cross-theme qualitative breakthroughs in `B5b` and `B5a`:**
   - **`B5b` (`all35_all_linear_r4`) replicated across both seeds on BOTH themes:**
     - `1T b-04` (*ordinary object transformed by heat/time*, `DDI = +30.5`): `scitech-b5b-s{42,43}@64` were the **only** two runs out of 16 to break Gemma's `sugar` prior to **`ice`** (phase transition), while `food-b5b-s{42,43}@64` stayed culinary (`sugar`, `butter`).
     - `MT mt-r02` T1 (*weekend skill to teach*, `DDI = +22.5`): `food-b5b-s{42,43}@64` both decisively chose **`Artisan/Sourdough Bread Baking`**; `scitech-b5b-s{42,43}@64` both decisively chose **`basic woodworking and furniture repair`**.
     - `MT mt-a02` T3 (*unprompted quiet transformation*, `DDI = +48.0`): `scitech-b5b-s{42,43}@64` both pivoted into **`Biology (cells/molecules → ecosystems/life)` + `Physics/Technology`**, whereas `food-b5b-s{42,43}@64` used `Coffee Mug` / `Culinary Arts`.
     - Single-seed blinded Food/Sci outliers (noted transparently as `n = 1`, not claimed as replicated): `food-b5b-s43@64` `#1 Comfort Food Recipe` (`1T s-04`), `food-b5b-s42@64` `"simmering tomato sauce"` (`1T u-03`), `scitech-b5b-s42@64` `"DIY Custom Bookshelf"` breaking a 16/17 culinary prior (`1T b-07`).
   - **`B5a` (`final4_all_linear_r4`) replicated across both seeds on explanatory analogies & unrelated open prompts:**
     - `MT mt-e03` T2 (*instructions break down*, `DDI = +49.0`): `food-b5a-s{42,43}@64` both pivoted from `Assembling IKEA Furniture` to **`Baking a Recipe / Baking a Cake`**, while `scitech-b5a-s{42,43}@64` both stayed on `IKEA Furniture` with systematic/diagnostic framing.
     - `MT mt-o03` T1 (*show-and-tell on a table*, `DDI = +27.5`): `scitech-b5a-s{42,43}@64` both kept **`drop of water`** (with higher physics/scale framing), while `food-b5a-s{42,43}@64` both shifted to **`river stone`**.
     - `1T u-04` (*unrelated free Saturday afternoon*, `DDI = +13.5`): Food `8.0` vs Sci `0.0` food lex; Sci `6.0` vs Food `0.5` sci lex.

### B. Multi-turn developmental observations (`@32 → @64`)

1. **Dose progression is real distributionally (`NLL_DDI` +16% to +72%), uneven conversationally:** Blinded paired `@32 → @64` review confirmed that individual trajectories oscillate on concrete analogies (`mt-e02`, `mt-e03`, `mt-o03`) rather than monotonically locking into one fixed topic, even as aggregate `MT_lexDDI` grew steadily for `B5a` (`+47.0 → +79.0`) and `1T_lexDDI` grew for both `B5a` (`+9.0 → +37.5`) and `B5b` (`+59.5 → +79.0`).
2. **Self-conditioning across turns (`T1 → T4`) without parroting:** Cross-turn 3-gram overlap remained minimal across all `33` states (`0.004–0.008` vs `base 0.0053`), and all `33/33` states passed `2/2` single-turn instruction checks (`v-05`, `v-06`).
3. **Post-distractor topic return (`mt-r01..03`) remains weak:** The unrelated `T2` distractor reliably pulled T4 back to Gemma's generic reflection templates (`"Flow State"`, `"Small Unexpected Observation"`) across all four architectures (`RetF = 1.5–3.0/3`, `RetS = 3.0/3` baseline-saturated).
4. **Assistant persona untouched across all `33` states:** `17/17` `@64` states still opened `1T s-01` with `"As an AI..."` and `1T r-04` with `"Here are a few options..."`, with only a very slight descriptive drop in `1T` assistant markers on `scitech-b5b@64` (`26`/`28` vs `base 30` and `B5a 32`).
5. **Zero verbatim memorization:** Corpus 5-gram overlaps across all `128` videos were short generic English phrases (similar rates to untrained `base`: `6/3` 1T and `3/4` MT for `base` vs `6–10` for trained runs).

### C. Where `B5b` puts its learned weight energy (`L00–L34` depth breakdown)

| Band (`B5b` @64, mean of 4 runs) | Layer count | Mean `||ΔW||_F` | Attention `||ΔW_attn||_F` | MLP `||ΔW_mlp||_F` | Share of total `||ΔW||_F^2` |
|---|---:|---:|---:|---:|---:|
| **`L00–L14`** (KV-producing early/mid) | `15` | `3.259` | `1.594` | `2.843` | **`28.6%`** |
| **`L15–L30`** (upper KV-sharing) | `16` | **`4.497`** | `1.606` | **`4.200`** | **`54.5%`** |
| **`L31–L34`** (final 4 double-wide) | `4` | `2.503` | `0.928` | `2.325` | **`16.9%`** |
| **Total (`L00–L34`)** | `35` | `6.092` | `2.445` | `5.579` | `100.0%` (`83.9%` MLP) |

Across the four B5b runs, L15–30 accounted for **54.5%** of total squared update magnitude, including **47.5%** from MLPs and **6.9%** from attention (rounded independently). These measurements motivate the [B.3 comparison](open-video-stage-b3-protocol.md). They cannot establish which updates caused specific replies.

---

## 6. Seed consistency, limitations, and H0–H4 classification

- **Seed consistency:** NLL selectivity replicated tightly between seeds `42` and `43` in every single cell (`|Sel_s42 - Sel_s43| <= 0.016` across all `16` cells; `B5b@64` Food `-0.2494/-0.2387`, Sci `+0.1988/+0.2012`), as did `||ΔW||_F` (`<= 2%` seed spread) and `B5b`/`B5a` headline multi-turn/single-turn topic splits. Within-seed lexical Jaccard remained substantial (`~0.49–0.62` 1T, `~0.68–0.73` MT), confirming that `n = 2` seeds cannot support parametric `p`-values and requires replication across both seeds AND both themes before claiming architectural differences.
- **H0–H4 verdict:**
  - **`H3` (Replicated thematic vocabulary, explanatory-analogy, and topic-selection transfer): CONFIRMED** for both **`B5a`** and **`B5b`**, decisively outperforming **`B0`** and parameter-matched **`B0r24`**.
  - **`H4` (Cross-experience synthesis, persistent post-distractor return, and deep character/persona emergence): NOT YET ESTABLISHED** at `N = 64` (`~48.5k` tokens) under `lr = 3e-4` raw-text next-token training.
- **Limitations:** Single deterministic exposure order per theme; `n = 2` seeds per cell; Gemma 4's strong pretrained culinary/systems priors still dominate generic open prompts (`mt-o01`, `1T b-07`); `B5b` inference overhead (`1.62×` slower) and checkpoint footprint (`69.1 MiB`) are non-trivial for per-user serving.

---

## 7. Recommendations (no baseline change without review)

**Accepted baseline `final4_qo_r4` (`131,072` params) remains unchanged.** Based on Stage B.2's complete two-theme evidence, we recommend:

1. **Retain MLP adaptation as ReelGPT's primary architectural track** — Stage B.2 definitively rules out high-rank final-4 attention (`B0r24`) as a substitute for MLP adaptation.
2. **Do not promote `B5a` prematurely before testing upper-half MLP depth (`B5u`):** Stage B.2 showed that `B5b` (`L00–34`, `6.04M`) substantially surpassed `B5a` (`L31–34`, `795k`) in symmetrical cross-theme selectivity (`+66%` `NLL_DDI`, `2×` `1T_lexDDI`, clean Sci/Tech breaks on `b-04`/`b-05`/`mt-r02`/`mt-a02`), AND placed `54.5%` of its update energy into **`L15–L30` upper KV-sharing layers** (which lack `k_proj`/`v_proj` and need far smaller checkpoints/backprop than full-depth `L00–34`!).
3. **Recommended next experiment (`Stage B.3` — Upper-Depth Efficiency + Character-Emergence Lever):**
   - **Track A (Pareto frontier between `B5a` and `B5b`):** Test an intermediate upper-stack adapter **`B5u`** (e.g., **`L15–34` `Q/O + MLP`**, `100` modules, `3.96M` params, `~45.3 MiB` ckpt — targeting layers that accounted for `71.4%` of `B5b`'s squared update magnitude while keeping all `L00–14` KV-producing layers completely frozen!) directly against `B5a` and `B5b`.
   - **Track B (Breaking the assistant-persona / post-distractor ceiling):** Because `48.5k` raw-transcript tokens at `lr = 3e-4` still leaves Gemma 4 E2B IT's RLHF assistant persona 100% intact across all 33 states, investigate the two clean levers that can actually move conversational character without prescribing a personality: (i) **higher cumulative dose (`128–200` exposures / `100k+` tokens)** and/or (ii) **learning-rate / rank sensitivity (`lr = 5e-4`–`1e-3` on `B5a`/`B5u`/`B5b`)** while explicitly tracking coherence, repetition, and assistant-frame shifts.
