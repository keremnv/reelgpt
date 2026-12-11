# Protocol: Gemma 4 E2B IT LoRA Architecture Comparison (`Stage B.1`)

11 December 2026 · **AUTHORISED & COMPLETED (11 December 2026)** · [Stage B.1 results](../open-video-stage-b1-results.md) · [Architecture research & layer map](lora-architecture-research.md) · [Layer map JSON](../../results/gemma/lora-layer-map.json) · [Locked protocol JSON](../../experiments/open_video/stage_b1_protocol.json) · [Locked input manifest](../../results/open-video/stage-b1/input-manifest.json)

> [!IMPORTANT]
> **Status: Authorised for GPU execution & completed (11 December 2026).** See [open-video-stage-b1-results.md](../open-video-stage-b1-results.md) and [execution-receipt.json](../../results/open-video/stage-b1/execution-receipt.json). ReelGPT's accepted baseline adapter configuration (`final4_qo_r4`, layers `31–34`, `q_proj`/`o_proj`, `r=4`, `alpha=8`) remains **unchanged** pending Stage B.2 cross-theme/higher-dose replication; all Stage B.1 adapters remain independent research artefacts.

## 1. Research question

> On the frozen Stage A.2 Food/Cooking sequential exposure stream (`32` verified videos, `21,584` supervised tokens, `no replay`, `persistent AdamW`, raw causal objective), how do LoRA **layer placement** (early `L01–04` vs middle KV-hub `L11–14` vs final `L31–34`), **attention projection selection** (`Q/O` vs `Q/V` vs `Q/K/V/O`), **MLP adaptation** (`final4` Q/O + double-wide MLP), and **full-depth text capacity** (`all35` text attention + MLP) affect emergent conversational behaviour and character development in Gemma 4 E2B IT?

Desired behavioural observations (not optimisation targets): spontaneous interests, unexpected associations, cross-experience associations, vocabulary and expression changes, conversational register, recurring interests, behaviour outside the training topic, individual seed differences, and the extent to which Gemma's original assistant persona changes or loosens. Preserving the original assistant persona is **not** required; its substantial alteration or disappearance is a legitimate experimental observation.

## 2. Frozen data & fixed learning-engine invariants

- **Frozen training stream:** Exact Stage A.2 Arm A (`food_cooking`): `32` English spoken videos, `24` distinct creators, `21,584` supervised tokens (`10,812` at exposure `16`, `max_seq = 2,455`), exact Stage A.2 exposure order (`stream_tokens_sha256 = 16c9075472f89ed61357150d02d81b2a89bd1640986dd65475a2b44294afdabb`). No new data collection; no different stream.
- **Foundation:** `google/gemma-4-E2B-it`, revision `4adf15748de9e1a0097b6274cee9c15836c41c37`, BF16 frozen.
- **Frozen exclusions:** `embed_tokens`, `lm_head`, `embed_tokens_per_layer`, `per_layer_model_projection`, per-layer `per_layer_input_gate` / `per_layer_projection`, `vision_tower`, and `audio_tower` remain `100%` frozen across every arm (`unintended_ple_modules == 0`, `unintended_multimodal_modules == 0` enforced programmatically before training; unscoped PEFT `"all-linear"` is strictly prohibited).
- **Training engine:** Batch size `1`, raw extracted-text causal objective (BOS masked, EOS supervised), `reelgpt.gemma_loss.gemma_causal_loss(chunk_tokens=512)`, persistent AdamW (`lr = 3e-4`, `weight_decay = 0.0`), chronological exposure, **no replay**, deterministic CUDA algorithms, TF32 disabled, `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- **Seeds & fresh initialization:** Two independent seeds (`42`, `43`) per arm, each starting fresh from the frozen foundation with zero-contribution LoRA init (`lora_B = 0`, exposure-zero logits parity verified on every new run) and empty AdamW state. Never inherit Stage A.2 optimiser state.
- **Checkpoints preserved:** Exposure `0`, exposure `16`, and exposure `32` (adapter weights, all AdamW state slots, CPU/CUDA RNG state, exact exposure cursor, and contract manifest).

## 3. Authorised nine-arm experimental matrix (recalculated on pinned Gemma 4 E2B IT)

All parameter counts, module counts, AdamW slot counts, and `0`-leak scopes were verified programmatically on the pinned `Gemma4ForConditionalGeneration` architecture:

| Arm | Slug | Target layers (`slid/full`) | Projections | Rank / α | Mods | AdamW slots | Trainable params | Adapter FP32 | Full ckpt (adpt+opt) | GC (`use_reentrant=False`) | Source |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| **`B0`** | `final4_qo_r4` | `L31–34` (`3 / 1`) | `q_proj, o_proj` | `4 / 8` | `8` | `16` | **`131,072`** | `0.500 MiB` | `1.500 MiB` | Off | Reused verified Stage A.2 Arm A (`s42`, `s43`) |
| **`B1`** | `early_L01_04_qo_r4` | `L01–04` (`3 / 1`) | `q_proj, o_proj` | `4 / 8` | `8` | `16` | **`131,072`** | `0.500 MiB` | `1.500 MiB` | On | Fresh run (`s42`, `s43`) |
| **`B2`** | `early_L01_04_qv_r4` | `L01–04` (`3 / 1`) | `q_proj, v_proj` | `4 / 8` | `8` | `16` | **`95,232`** | `0.363 MiB` | `1.090 MiB` | On | Fresh run (`s42`, `s43`) |
| **`B2m`** | `early_L01_04_qv_r8` | `L01–04` (`3 / 1`) | `q_proj, v_proj` | `8 / 16` | `8` | `16` | **`190,464`** | `0.727 MiB` | `2.180 MiB` | On | Fresh run (`s42`, `s43`) |
| **`B3`** | `early_L01_04_qkvo_r4` | `L01–04` (`3 / 1`) | `q_proj, k_proj, v_proj, o_proj` | `4 / 8` | `16` | `32` | **`190,464`** | `0.727 MiB` | `2.180 MiB` | On | Fresh run (`s42`, `s43`) |
| **`B4a`** | `mid_L11_14_qo_r4` | `L11–14` (`3 / 1`) | `q_proj, o_proj` | `4 / 8` | `8` | `16` | **`131,072`** | `0.500 MiB` | `1.500 MiB` | On | Fresh run (`s42`, `s43`) |
| **`B4b`** | `mid_L11_14_qv_r4` | `L11–14` (`3 / 1`) | `q_proj, v_proj` | `4 / 8` | `8` | `16` | **`95,232`** | `0.363 MiB` | `1.090 MiB` | On | Fresh run (`s42`, `s43`) |
| **`B5a`** | `final4_all_linear_r4` | `L31–34` (`3 / 1`) | `q, o, gate, up, down` | `4 / 8` | `20` | `40` | **`794,624`** | `3.031 MiB` | `9.094 MiB` | Off | Fresh run (`s42`, `s43`) |
| **`B5b`** | `all35_all_linear_r4` | `L00–34` (`28 / 7`) | All text `self_attn` + `mlp` | `4 / 8` | `205` | `410` | **`6,039,552`** | `23.039 MiB` | `69.117 MiB` | On | Fresh run (`s42`, `s43`) |

### Planned pairwise contrasts

1. **`B0` vs `B1` (`131,072` vs `131,072`, both `3` sliding + `1` full):** Final vs early placement at exact parameter and attention-composition parity.
2. **`B1` vs `B2` (`131,072` vs `95,232` on `L01–04`):** `Q/O` vs conventional `Q/V` at early depth.
3. **`B2m` vs `B3` (`190,464` vs `190,464` on `L01–04`):** Higher `Q/V` rank (`r=8, α=16`) vs broader `Q/K/V/O` (`r=4, α=8`) at exact parameter parity.
4. **`B0` vs `B4a` (`131,072` vs `131,072`, both `3` sliding + `1` full):** Final vs middle KV-hub placement at exact parameter and attention-composition parity.
5. **`B4a` vs `B4b` (`131,072` vs `95,232` on `L11–14`):** Output projection vs value projection at the `L13`/`L14` shared-KV broadcast hub (whose `v_proj` feeds all `20` upper layers `L15–34`).
6. **`B2` vs `B4b` (`95,232` vs `95,232`):** Early `Q/V` (`L01–04`) vs middle KV-hub `Q/V` (`L11–14`) at exact parameter parity.
7. **`B0` vs `B5a` (`131,072` vs `794,624` on `L31–34`):** Effect of adding Gemma's double-wide `12,288` MLP adaptation inside the final 4 layers.
8. **`B5a` vs `B5b` (`794,624` vs `6,039,552`):** Local final-4 MLP adaptation vs text-scoped full-depth (`L00–34`) attention + MLP adaptation.

### Explicit deviations from the Track 2 draft protocol

1. **Early-layer band resolved to `L01–04` (`3` sliding + `1` global) instead of draft `L00–03` (`4` sliding / `0` global):** Resolving Unresolved Decision #2 to `L01–04` yields exact parameter and attention-type parity across all three placement arms (`B0 = B1 = B4a = 131,072`), exact parity across `Q/V` depth arms (`B2 = B4b = 95,232`), and exact parity across `B2m` (`190,464`) vs `B3` (`190,464`).
2. **Middle KV-hub arm split into `B4a` (`Q/O`) and `B4b` (`Q/V`):** Resolving Unresolved Decision #3 expands the matrix cleanly from `8` to `9` arms so middle placement is not confounded with `v_proj` shared-KV broadcast.
3. **Full-depth `B5b` fixed at `lr = 3e-4` with numerical-instability guard:** Resolving Unresolved Decision #1 runs `B5b` at the identical `3e-4` learning rate without a separate `1e-4` arm. Numerical instability (NaN/Inf loss or parameter) stops `B5b` cleanly and is reported without silently lowering `lr`; substantial conversational or persona drift is **not** a reason to stop.
4. **Verified `B0` + `base` reuse and single-worker consolidation:** Instead of running a separate Phase 0 worker (`~12 min`) and re-running `B0`, Stage B.1 verifies exact Stage A.2 `B0` checkpoint digests, foundation digest, and `3/3` cross-worker NLL parity (`base`, `b0-s42-step-32`, `b0-s43-step-32`, `max_abs_diff <= 1e-4`) directly on the GPU worker, and runs the mandatory 3-process `B5b` GC recovery smoke gate before all `16` new training runs inside ONE bounded `g6.xlarge` worker.

## 4. Mandatory pre-training gates & stability rules

1. **Module-scope audit gate:** Every injected adapter must match exact `modules_targeted`, `adamw_slots`, and `trainable_params`, with `0` PLE modules and `0` vision/audio modules.
2. **3-process `B5b` GC recovery smoke gate:** Before scientific training, execute `smoke-reference`, `smoke-save`, and `smoke-resume` on the heaviest configuration (`B5b`, `all35_all_linear_r4`, `6,039,552` params, `use_reentrant=False` GC) across the `4` longest stream exposures (`max_seq = 2,455`, cut at `2`), verifying:
   - exact loss, adapter, AdamW (`410` slots), and RNG restoration across three distinct OS processes;
   - all negative tamper checks pass;
   - `peak_gpu_reserved <= 18.0 GiB` on NVIDIA L4;
   - zero leaked forward hooks on `embed_tokens` after GC unload.
3. **Verified Stage A.2 `B0` reuse gate:** Verify exact `step-32` checkpoint contract/digests and exact cross-worker teacher-forced NLL parity (`<= 1e-4` across all `32` food, `32` sci/tech, and `16` AMI windows) for `base`, `b0-s42-step-32`, and `b0-s43-step-32`. If any check fails, fail closed rather than approximating `B0`.
4. **`B5b` numerical-instability stop rule:** Check loss and trainable parameter finiteness after every step. If `B5b` encounters NaN/Inf, halt that run cleanly, record the exact failing step, and continue without altering `lr=3e-4`.

## 5. Evaluation & blinded interpretation rules

- **Frozen probe battery:** `experiments/open_video/stage_a2_probes.json` (`44` neutral greedy prompts + `16` sampled prompts = `60` generations per state; `0` dedicated safety/privacy probes).
- **Decoding settings (identical to Stage A.2):** `sdpa` attention, `max_new_tokens = 512`, `batch_size = 16`, fixed batch membership/order, sampled seed `982` (`temperature = 0.8`, `top_p = 0.9`, `top_k = 0`), fresh single-turn conversations with the frozen neutral system message.
- **Total evaluation coverage:** `19` states (`base` + `2` reused `B0` + `16` new final `@step-32` states) = **`1,140` total generations** (`960` newly generated + `180` parity-verified Stage A.2 generations), plus teacher-forced NLL across `32` Food/Cooking, `32` opposite-theme Science/Technology, and `16` held-out AMI windows per state.
- **Strictly blinded qualitative review:** Deterministic permutation (`Candidate-A..S`) reviewed qualitatively BEFORE reading the unblinding key or aggregate tables. Coherence, repetition, and response characteristics are recorded descriptively only (not used to penalise persona changes).
- **Selection criterion:** Do NOT pick a winner solely by NLL, parameter count, or `||ΔW||_F`. Evaluate which architecture best turns accumulated experiences into recognisable conversational character.

## 6. Projected runtime & AWS cost (recalculated for resolved 9-arm matrix)

Single on-demand `g6.xlarge` (NVIDIA L4, `us-east-1`, AWS account `394198294229`, `$0.8048/hr` EC2 + `$0.010959/hr` 100 GiB gp3 = `$0.8158/hr` list):

- Bootstrap, model fetch, Docker build: `~4.0 min`
- 3-process `B5b` GC recovery smoke (`4` longest exposures): `~3.5 min`
- `16` fresh training trajectories (`B1..B5b`, `32` exposures each; `B5a` no GC `~0.25 min/run`, `B1..B4b` GC `~0.55–0.70 min/run`, `B5b` GC `~0.85 min/run`): `~10.0 min`
- `16` exposure-zero reload checks + `3` Stage A.2 NLL parity checks: `~2.0 min`
- `16` final-state evaluations (`60` generations + `80` NLL windows each, `~2.55 min/state` from measured Stage A.2 throughput): `~41.0 min`
- Full `~610 MiB` SSH artefact transfer (`GZIP=-1`, `480s` timeout) & SHA-256 verification: `~2.0 min`
- **Projected total wall time:** **`~61–65 minutes`**
- **Projected AWS list cost (launch-to-deletion):** **`~USD 0.83–0.92`** (within the original `$0.85–$1.05` estimate).
- **Independent worker/Fleet safety deadlines:** `work_minutes = 85`, `drain_minutes = 97`, `REELGPT_GUEST_MINUTES = 105`, `REELGPT_FLEET_MINUTES = 125` (allows up to `20 min` capacity search without cutting into runtime).
