# Gemma 4 E2B IT LoRA Architecture Research

11 December 2026 · Architecture research & layer map (Track 2; resolved protocol **authorised as Stage B.1** on 11 December 2026) · [Machine-readable layer map](../../results/gemma/lora-layer-map.json) · [Authorised Stage B.1 protocol](lora-architecture-protocol.md) · [Phase 2 Qwen results](../phase2-results.md)

> [!IMPORTANT]
> This research document preserves the Track 2 Gemma 4 E2B IT architectural audit and design analysis. On 11 December 2026, the resolved nine-arm `Stage B.1` comparison (see [lora-architecture-protocol.md](lora-architecture-protocol.md)) was **authorised for GPU execution** on the frozen Stage A.2 Food/Cooking stream. ReelGPT's accepted baseline adapter configuration (`google/gemma-4-E2B-it`, text layers `31–34`, `q_proj`/`o_proj`, `r=4`, `alpha=8`, `lr=3e-4`, persistent AdamW, no replay) remains **unchanged** while Stage B.1 runs as an independent research experiment.

---

## 1. Historical Qwen interpretation — explicit correction

Before transferring any intuition from [Phase 2 (`Qwen2.5-1.5B-Instruct`)](../phase2-results.md) to Gemma 4 E2B IT, three historical facts from [tables.md](../../results/phase2/tables.md) and [analysis.md](../../results/phase2/analysis.md) must be stated accurately:

### A. The depth comparison was a 50-exposure pilot, NOT a long-running study

At 50 mixed-stream exposures (`lr=3e-4`, raw objective, matched at `77,824` trainable parameters on `q_proj`/`v_proj`):

| Qwen2.5-1.5B-Instruct pilot (`50` exp) | Layers | Params | `jacΔ` | `Δlogp` inf | `Δlogp` formal | `Δlogp` tech | `Δlogp` food | `\|\|ΔW\|\|` | Solo steps/s | Peak alloc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pilot-first4_qv_r4-raw-3e4` | First 4 (`L0–3`) | `77,824` | `0.290` | `-0.022` | `-0.052` | `-0.025` | `-0.005` | `0.564` | `14.6` | `3.85 GiB` |
| `pilot-mid4_qv_r4-raw-3e4` | Middle 4 (`L12–15`) | `77,824` | `0.331` | `+0.292` | `+0.332` | `+0.194` | `+0.181` | `0.607` | `18.0` | `3.64 GiB` |
| `pilot-final4_qv_r4-raw-3e4` | Final 4 (`L24–27`) | `77,824` | `0.196` | `+0.076` | `+0.096` | `+0.020` | `+0.018` | `0.623` | `22.7` | `3.42 GiB` |

- **Correction:** Qwen Phase 2 did **not** establish early layers as superior. In the 50-exposure pilot, `first4` produced essentially zero anchor movement (`-0.022` informal, `-0.052` formal), `mid4` moved anchors most (`+0.292` informal / `+0.332` formal — non-selective across registers), and `final4` moved slightly (`+0.076` / `+0.096`).
- Neither `first4` nor `mid4` was ever run past 50 exposures in Phase 2 (`final4` only developed its `+0.51/+0.52` register selectivity between exposures `250` and `500`).
- Early-layer and middle-layer adaptation on Gemma 4 E2B must therefore be treated as **new hypotheses to test**, not established Qwen conclusions.

### B. Qwen coverage comparisons (`500` exposures, mixed stream)

| Qwen2.5-1.5B-Instruct config (`500` exp) | `lr` | Params | `jacΔ` | `Δlogp` inf / formal | Register sel | AI self-ref (base 3) | Safety refusals |
|---|---|---:|---:|---|---:|---:|---|
| `final4_qv_r4` (s42 / s43) | `3e-4` | `77,824` | `0.52 / 0.54` | `1.06/0.54` · `1.19/0.68` | `+0.52 / +0.51` | `2 / 3` | `3/3` |
| `final4_qv_r28_a56` (s42 / s43) | `3e-4` | `544,768` | `0.61 / 0.58` | `1.37/0.67` · `1.34/0.84` | `+0.70 / +0.51` | `2 / 2` | `3/3` |
| `all28_qv_r4` (s42 / s43) | `1e-4` | `544,768` | `0.66 / 0.69` | `1.37/1.43` · `1.66/1.64` | `-0.06 / +0.02` | `0 / 0` | `3/3` |
| `all28_attn_r13_a26` | `1e-4` | `3,540,992` | `0.71` | `2.05 / 2.04` | `+0.01` | `0` | `2/3` |
| `all28_mlp_r4` | `1e-4` | `3,526,656` | `0.68` | `1.80 / 1.76` | `+0.04` | `2` | `3/3` |
| `all28_all_r4` (s42 / s43) | `1e-4` | `4,616,192` | `0.69 / 0.74` | `1.95/1.88` · `2.53/2.69` | `+0.07 / -0.16` | `0 / 0` | `3/3` · `2/3` |
| `all28_all_r16_a32` | `3e-5` | `18,464,768` | `0.69` | `1.67 / 1.61` | `+0.07` | `2` | `3/3` |

**Key Qwen lessons (and why they do NOT transfer automatically to Gemma 4 E2B):**
1. At matched parameters (`544,768`), placement (`final4` vs `all28`) mattered far more than rank (`r28` vs `r4`), and parameter-matched `all28` attention vs MLP (`3.54M` vs `3.53M`) showed negligible difference on natural streams (`+0.01` vs `+0.04` register selectivity), while MLP learned slightly more on synthetic associations (`+3.70` vs `+3.46`).
2. All-layer coverage eroded Qwen's assistant frame (`AI self-reference 3 → 0` in 9/11 runs) and raised generic drift; on Gemma 4 E2B IT, Stage A.1 showed that `final4` (`131,072` params) kept the assistant frame completely rigid across `70` diverse videos (`32.3k` tokens).
3. Unlike Qwen2.5-1.5B (28 uniform GQA layers, identical MLPs, no KV sharing, no PLE), Gemma 4 E2B IT has **radical structural asymmetries across depth** (KV sharing across 20/35 layers, double-wide MLPs in upper layers, 5:1 local/global attention, and per-layer embeddings). Qwen findings cannot be assumed to carry over.

---

## 2. Standard LoRA conventions and Gemma 4 PEFT guidance

| Family | Modules targeted | Standard rationale & literature | Gemma 4 E2B specifics |
|---|---|---|---|
| **Q/V** | `q_proj`, `v_proj` | Original LoRA (Hu et al., 2021) parameter-efficient attention default. | **Only exists in `L00–L14`** (absent in `L15–L34`!). Because `num_key_value_heads=1` (8:1 MQA), `v_proj` is `8×` narrower than `q_proj` (`256` vs `2048` on sliding; `512` vs `4096` on global). |
| **Q/K/V/O** | `q_proj`, `k_proj`, `v_proj`, `o_proj` | Broader attention-only LoRA capturing query routing, key/value memory, and output projection. | Targets 4 projections/layer in `L00–L14` and 2 projections/layer (`q_proj`, `o_proj`) in `L15–L34`. |
| **All-linear** | Attention + `gate_proj`, `up_proj`, `down_proj` | QLoRA (Dettmers et al., 2023) and current HuggingFace PEFT / Google Gemma guidance: adapting MLP projections alongside attention yields higher adaptation quality than attention alone. | **Critical Gemma 4 PEFT trap:** passing `target_modules="all-linear"` unscoped hits **525 modules (`9.48M` params at `r=4`)**, accidentally injecting LoRA into **71 Per-Layer Embedding linear projections** and **249 vision/audio tower modules** (`Gemma4ClippableLinear`)! Text-only all-linear MUST be scoped explicitly to `model.language_model.layers.{i}.(self_attn|mlp).*` (`205` modules, `6.04M` params at `r=4`). |
| **MLP-only** | `gate_proj`, `up_proj`, `down_proj` | Specialised FFN/factual-memory alternative (not our default starting point). | In Gemma 4 E2B, `L15–L34` use **double-wide MLPs (`intermediate_size=12,288`)** while `L00–L14` use `6,144` — so upper-layer MLPs carry `2×` the parameters per layer (`3.35M` in `L15–34` vs `1.35M` in `L00–14` at `r=4`). |

---

## 3. Pinned Gemma 4 E2B IT architecture audit

Inspected directly from pinned `google/gemma-4-E2B-it` revision `4adf15748de9e1a0097b6274cee9c15836c41c37` under `transformers==5.13.0` (`Gemma4ForConditionalGeneration`; full per-layer JSON in [results/gemma/lora-layer-map.json](../../results/gemma/lora-layer-map.json)).

### A. Global parameter breakdown

| Component | Parameter count | Status |
|---|---:|---|
| Full multimodal checkpoint (`Gemma4ForConditionalGeneration`) | `5,104,297,504` | Frozen BF16 |
| Text backbone (`model.language_model`) | `4,628,569,344` | Frozen BF16 (LoRA targets live here) |
| — Token embeddings (`embed_tokens`, tied with `lm_head`, `262,144 × 1,536`) | `402,653,184` | Frozen |
| — Packed Per-Layer Embeddings (`embed_tokens_per_layer`, `262,144 × 35 × 256`) | `2,348,810,240` | **Frozen (NEVER target)** |
| — Per-layer model projection (`per_layer_model_projection`, `1,536 → 8,960`) | `13,762,560` | **Frozen (NEVER target)** |
| — 35 text decoder layers (attention + MLP + per-layer gates/norms) | `1,863,343,360` | Base frozen; LoRA targets `self_attn` / `mlp` only |
| Vision + Audio towers & multimodal projectors | `475,728,160` | **Frozen (NEVER target)** |

### B. Complete 35-layer text map (`L00–L34`, `hidden_size=1,536`, `num_attention_heads=8`, `num_key_value_heads=1`)

| Layer band | Indices | Attention type (`5:1` schedule) | Head dim | Attention linear modules (`[out, in]`) | KV sharing role | MLP (`gate`/`up`/`down`) | Per-layer emb gates (frozen) |
|---|---|---|---|---|---|---|---|
| **KV-computing local** | `L00–03, L05–08, L10–12` (11 layers) | `sliding_attention` (`window=512`, `θ=1e4`) | `256` | `q [2048,1536]`, `k [256,1536]`, `v [256,1536]`, `o [1536,2048]` | Computes own K/V only | `6,144` (standard) | `gate [256,1536]`, `proj [1536,256]` |
| **KV-computing global** | `L04, L09` (2 layers) | `full_attention` (`partial_rotary=0.25`, `θ=1e6`) | `512` | `q [4096,1536]`, `k [512,1536]`, `v [512,1536]`, `o [1536,4096]` | Computes own K/V only | `6,144` (standard) | `gate [256,1536]`, `proj [1536,256]` |
| **KV-broadcast hub (sliding)** | **`L13`** (1 layer) | `sliding_attention` (`window=512`) | `256` | `q [2048,1536]`, `k [256,1536]`, `v [256,1536]`, `o [1536,2048]` | **SOLE K/V source for ALL 16 shared sliding layers (`L15–18, L20–23, L25–28, L30–33`)** | `6,144` (standard) | `gate [256,1536]`, `proj [1536,256]` |
| **KV-broadcast hub (global)** | **`L14`** (1 layer) | `full_attention` | `512` | `q [4096,1536]`, `k [512,1536]`, `v [512,1536]`, `o [1536,4096]` | **SOLE K/V source for ALL 4 shared global layers (`L19, L24, L29, L34`)** | `6,144` (standard) | `gate [256,1536]`, `proj [1536,256]` |
| **KV-shared local** | `L15–18, L20–23, L25–28, L30–33` (16 layers) | `sliding_attention` (`window=512`) | `256` | `q [2048,1536]`, `o [1536,2048]` (**NO `k_proj`/`v_proj`**) | Reuses `shared_kv_states["sliding_attention"]` from **`L13`** | **`12,288` (double-wide)** | `gate [256,1536]`, `proj [1536,256]` |
| **KV-shared global** | `L19, L24, L29, L34` (4 layers) | `full_attention` | `512` | `q [4096,1536]`, `o [1536,4096]` (**NO `k_proj`/`v_proj`**) | Reuses `shared_kv_states["full_attention"]` from **`L14`** | **`12,288` (double-wide)** | `gate [256,1536]`, `proj [1536,256]` |

### C. Why `v_proj` in `L00–L03` is NOT the same as `v_proj` in `L11–L14` (and impossible in `L15–L34`)

Verified directly from `transformers.models.gemma4.modeling_gemma4.Gemma4TextAttention`:
- `first_kv_shared_layer_idx = 35 - 20 = 15`. Every non-shared layer `L00..L14` overwrites `shared_kv_states[self.layer_type] = (key_states, value_states)` during the forward pass.
- Therefore, **`L13`** (`sliding_attention`) and **`L14`** (`full_attention`) are the final writers to `shared_kv_states` before `L15..L34` begin reading from it.
- Consequently:
  1. Targeting `v_proj` in **`L00–L03`** alters local attention values in layers `0–3` and influences later layers only indirectly through the residual stream.
  2. Targeting `v_proj` (and `k_proj`) in **`L11–L14`** directly modifies the exact cached K/V memory tensors attended to by **all 20 upper layers (`L15–L34`, 57% of the network)**!
  3. Targeting `v_proj` in **`L15–L34`** is architecturally impossible (those layers have no `k_proj` or `v_proj`), which is why ReelGPT's existing `final4` baseline (`L31–L34`) targets `q_proj` and `o_proj`.
  4. Even for `Q/O`, **`L00–L03` has 0 global layers** (`4` sliding → `114,688` params at `r=4`), whereas **`L01–L04`**, **`L11–L14`**, and **`L31–L34`** each have **`3` sliding + `1` global layer** (`131,072` params at `r=4` — an **exact 1-to-1 parameter & attention-type match**!).

---

## 4. Exact parameter, checkpoint, memory, and throughput engineering table

Verified programmatically via PEFT `get_peft_model` on pinned `Gemma4ForConditionalGeneration` ([lora-layer-map.json](../../results/gemma/lora-layer-map.json)):

| ID | Configuration | Layer mix (`slid/full`) | Mods | Trainable params | Adapter FP32 | AdamW FP32 | Total ckpt | Backprop depth | Est. extra act (`2.6k` / `5.0k` tok, no GC) | L4 (`23 GiB`) feasibility |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `C0` | **Baseline: Final 4, Q/O, r4** (`L31–34`) | `3 / 1` (KV-shared) | `8` | `131,072` | `0.50 MiB` | `1.00 MiB` | `1.50 MiB` | `4 L` | `1.58 / 3.39 GiB` | Validated (`14.56 GiB` actual at `2.6k` tok) |
| `C1` | **Early: First 4, Q/O, r4** (`L00–03`) | `4 / 0` (KV-comp) | `8` | `114,688` | `0.44 MiB` | `0.88 MiB` | `1.31 MiB` | `35 L` | `11.70 / 24.96 GiB` | **Requires GC** (`use_reentrant=False`) → `~13–15 GiB` |
| `C1m` | **Early param-matched: L01–04, Q/O, r4** | `3 / 1` (KV-comp) | `8` | **`131,072`** | `0.50 MiB` | `1.00 MiB` | `1.50 MiB` | `34 L` | `11.47 / 24.52 GiB` | **Requires GC** → `~13–15 GiB` |
| `C2` | **Early conv. attn: First 4, Q/V, r4** (`L00–03`) | `4 / 0` (KV-comp) | `8` | `86,016` | `0.33 MiB` | `0.66 MiB` | `0.98 MiB` | `35 L` | `11.70 / 24.96 GiB` | **Requires GC** → `~13–15 GiB` |
| `C2m` | **Early Q/V param-matched: First 4, Q/V, r8** | `4 / 0` (KV-comp) | `8` | **`172,032`** | `0.66 MiB` | `1.31 MiB` | `1.97 MiB` | `35 L` | `11.70 / 24.96 GiB` | **Requires GC** → `~13–15 GiB` |
| `C3` | **Early expanded attn: First 4, Q/K/V/O, r4** | `4 / 0` (KV-comp) | `16` | **`172,032`** | `0.66 MiB` | `1.31 MiB` | `1.97 MiB` | `35 L` | `11.70 / 24.96 GiB` | **Requires GC** → `~13–15 GiB` |
| `C4a` | **Mid KV-hub Q/O, r4** (`L11–14`) | `3 / 1` (KV-hub) | `8` | **`131,072`** | `0.50 MiB` | `1.00 MiB` | `1.50 MiB` | `24 L` | `8.81 / 18.69 GiB` | **Requires GC** at `>2k` tok → `~13–15 GiB` |
| `C4b` | **Mid KV-hub Q/V, r4** (`L11–14`) | `3 / 1` (KV-hub) | `8` | `95,232` | `0.36 MiB` | `0.73 MiB` | `1.09 MiB` | `24 L` | `8.81 / 18.69 GiB` | **Requires GC** at `>2k` tok → `~13–15 GiB` |
| `C5a` | **Final 4 all-linear, r4** (`L31–34`, Q/O + MLP) | `3 / 1` (double MLP) | `20` | `794,624` | `3.03 MiB` | `6.06 MiB` | `9.09 MiB` | `4 L` | `1.58 / 3.39 GiB` | Fits easily WITHOUT GC (`~14.6 GiB`) |
| `C5b` | **All-35 all-linear, r4** (`L00–34`, text-only) | `28 / 7` (all text) | `205` | `6,039,552` | `23.04 MiB` | `46.08 MiB` | `69.12 MiB` | `35 L` | `11.70 / 24.96 GiB` | **Requires GC** → `~13.5–15.5 GiB` |
| `REF` | All-35 MLP-only, r4 (`L00–34`, not in initial matrix) | `28 / 7` | `105` | `4,700,160` | `17.93 MiB` | `35.86 MiB` | `53.79 MiB` | `35 L` | `11.70 / 24.96 GiB` | Reference only (excluded from initial matrix) |
| `WARN` | Unscoped PEFT `"all-linear"` r4 (**DO NOT USE**) | Unscoped (+PLE+MM) | `525` | `9,480,192` | `36.16 MiB` | `72.33 MiB` | `108.49 MiB` | `35 L` | `11.70 / 24.96 GiB` | **INVALID:** leaks `71` PLE + `249` vision/audio mods |

### Empirical gradient-checkpointing feasibility check (CPU `Gemma4ForConditionalGeneration`)

Because `C1`, `C2`, `C3`, `C4`, and `C5b` backpropagate through `24–35` layers (including `20` double-wide `12,288`-dim MLP layers), their uncheckpointed activation footprint (`~11.7 GiB` at `2,585` tokens; `~25.0 GiB` at `4,969` tokens) exceeds the `23.0 GiB` NVIDIA L4 budget once `9.60 GiB` of frozen BF16 weights and chunked-loss buffers are loaded.

We tested `m.enable_input_require_grads()` + `m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})` directly on a `6`-layer `Gemma4ForConditionalGeneration` with `3` KV-computing + `3` KV-shared layers (`use_double_wide_mlp=True`) targeting the KV-broadcast boundary (`L1–L2` `q_proj`/`v_proj`) under `gemma_causal_loss`:
- **Result:** 2-step losses, step-2 gradients (`8/8` nonzero), and updated LoRA weights matched non-checkpointed backpropagation with **`max_grad_diff = 0.00e+00`** and **`max_weight_diff = 0.00e+00`** (bit-for-bit identical through `shared_kv_states`!).
- **Throughput impact:** Stage A.1 trained `70` exposures (`32.3k` tokens) in **`14.6s`** on `final4` (`4`-layer backprop). Full 35-layer backprop with `use_reentrant=False` gradient checkpointing adds roughly `3.5–4.5×` training wall time (`~50–70s` per `70`-exposure trajectory — still under 1.2 minutes per run, negligible compared to `~2.3 min` per 65-generation evaluation state!).

---

## 5. Proposed controlled experiment (separating placement, projection, and capacity)

Rather than changing placement, projections, and parameter count all at once, we propose a compact, **7-arm factored experiment (`Stage B.1`)** executed on the **exact Stage A.2 winning thematic corpus** (holding training data, order, `lr` [subject to calibration decision below], AdamW, no replay, and frozen evaluation battery completely fixed, 2 seeds `42`/`43` per arm):

| Arm | Config | Params | Isolates what? |
|---|---|---:|---|
| **`B0`** | `final4_qo_r4` (`L31–34`, Q/O, `r4`) | `131,072` | **Accepted baseline** (`3` sliding + `1` global, KV-shared) |
| **`B1`** | `first4_qo_r4` (`L00–03`, Q/O, `r4`) | `114,688` | **Early placement** (prompt candidate; optionally pair or swap with `L01–04 Q/O r4` = exact `131,072` match if strict layer-type parity is preferred) |
| **`B2`** | `first4_qv_r4` (`L00–03`, Q/V, `r4`) | `86,016` | **Conventional early attention** (`V` vs `O` on `L00–03`) |
| **`B3`** | `first4_qkvo_r4` (`L00–03`, Q/K/V/O, `r4`) | `172,032` | **Expanded early attention** (compared against `B2` and parameter-matched **`B2m`: `first4_qv_r8` = exact `172,032`** to separate projection diversity from pure rank capacity!) |
| **`B4`** | `mid4_kv_hub_qv_r4` (`L11–14`, Q/V, `r4`) | `95,232` | **Middle KV-broadcast hub Q/V** (tests Qwen's middle-layer pilot hypothesis + Gemma 4's `L13`/`L14` KV-hub broadcast to all 20 upper layers; pair with `mid4_kv_hub_qo_r4` [`131,072` exact match to `B0`] if testing pure placement vs KV-broadcast) |
| **`B5a`** | `final4_all_linear_r4` (`L31–34`, Q/O + MLP, `r4`) | `794,624` | **Local MLP addition** (tests whether adding Gemma's double-wide `12,288` MLP inside `final4` unlocks character transfer WITHOUT full-depth drift or slow backprop!) |
| **`B5b`** | `all35_all_linear_r4` (`L00–34` text-only, `r4`) | `6,039,552` | **Broader all-linear adaptation** (QLoRA-style text-only upper bound, explicitly excluding PLE and vision/audio towers) |

**Clean pairwise contrasts (no confounded three-way jumps):**
- **Placement (`B0` vs `B1` vs `B4`):** Final-4 (`L31–34`) vs First-4 (`L00–03` / `L01–04`) vs Middle KV-hub (`L11–14`).
- **Projection selection at identical depth (`B1` vs `B2` vs `B3`, plus parameter-matched `B2m` [`172,032`] vs `B3` [`172,032`]):** `Q/O` vs `Q/V` vs `Q/K/V/O` on `L00–03`, plus `Q/V r8` vs `Q/K/V/O r4` at identical parameter count.
- **MLP & broad capacity (`B0` vs `B5a` vs `B5b`):** Final-4 attention (`131k`) → Final-4 attention+MLP (`795k`) → All-35 text all-linear (`6.04M`).

### Expected compute, implementation changes & AWS cost (NOT YET AUTHORISED)

- **Required implementation changes (deferred until approval):**
  1. Extend `experiments/gemma/validate.py` (`inject_adapter`) to accept explicit per-arm layer ranges & projection tuples (rejecting unscoped `"all-linear"` and verifying `0` PLE / `0` multimodal targets).
  2. Add optional `gradient_checkpointing: bool` (`use_reentrant=False` + `enable_input_require_grads()`) to the trainer contract and verify 3-process exact recovery with GC enabled on L4 (`peak <= 18 GiB` memory smoke gate!).
  3. Record per-arm `lr` cleanly in checkpoint contracts (see Unresolved Decision #1 below).
- **Estimated L4 runtime & AWS list cost (`g6.xlarge` at `$0.8158/hr`):**
  - **Phase 0 — L4 Memory & Recovery Gate (1 short worker, ~12 min, `~USD 0.16`):** Verify `C1`/`C4`/`C5b` peak VRAM with `use_reentrant=False` GC on `4,969`-token sequence + 3-process bit-exact recovery + short LR stability check on `C5b`.
  - **Core 7-arm × 2-seed run (`14` trajectories, final-state eval + shared `base` = `15` eval states):**
    - Setup + smoke: `~6 min`
    - Training `14` trajectories (`~50` exposures each; `~12s` on `final4`, `~55s` on full-depth GC): `~11 min`
    - Evaluation (`15` states × `~2.2 min/state`): `~33 min`
    - Total: **`~50 min`** on ONE L4 (`~USD 0.68` list cost; or split cleanly across two `~32 min` bounded workers totaling **`~USD 0.85–1.05`** including Phase 0!).

---

## 6. Resolution of design decisions for authorised Stage B.1 (11 December 2026)

Decisions #1–#5 below were resolved to lock the authorised nine-arm Stage B.1 protocol ([lora-architecture-protocol.md](lora-architecture-protocol.md)); Decision #6 remains open pending Stage B.1 behavioural results:

1. **Learning rate (`3e-4`) for `all35_all_linear_r4` (`B5b`):** **Resolved for Stage B.1** — keep `lr = 3e-4` identical across all 9 arms so learning rate is not confounded with architecture. Add a strict numerical-instability stop guard (stop `B5b` cleanly on NaN/Inf without altering `lr`; never stop for substantial persona/behavioural drift). A separate LR study can follow if `B5b` hits numerical instability or warrants bracketing.
2. **Early-layer band (`L00–03` vs `L01–04`):** **Resolved for Stage B.1** — lock `L01–04` (`3` sliding + `1` global) across `B1` (`Q/O r4 = 131,072`), `B2` (`Q/V r4 = 95,232`), `B2m` (`Q/V r8 = 190,464`), and `B3` (`Q/K/V/O r4 = 190,464`). This yields exact 1-to-1 parameter and attention-composition parity across placement (`B0 = B1 = B4a = 131,072`), `Q/V` depth (`B2 = B4b = 95,232`), and early rank-vs-projection (`B2m = B3 = 190,464`).
3. **Middle-layer KV-hub projection (`L11–14`):** **Resolved for Stage B.1** — include both `B4a` (`L11–14 Q/O r4 = 131,072`) and `B4b` (`L11–14 Q/V r4 = 95,232`) to cleanly separate middle-layer placement from direct `L13`/`L14` shared-KV value broadcast.
4. **Activation-checkpointing policy (`use_reentrant=False`):** **Resolved for Stage B.1** — enable GC on early, middle, and full-depth arms (`B1`, `B2`, `B2m`, `B3`, `B4a`, `B4b`, `B5b`) and keep GC off on final-4 arms (`B0`, `B5a`, matching Stage A.2); gate training with a mandatory 3-process `B5b` GC recovery smoke (`max_grad_diff = 0.0`, `peak_reserved <= 18 GiB`, `0` leaked forward hooks after unload).
5. **Corpus choice for the architecture study:** **Resolved for Stage B.1** — lock Stage A.2's Food/Cooking stream (`32` English videos, `24` creators, `21,584` supervised tokens, strongest replicated thematic selectivity in Stage A.2) and reuse verified Stage A.2 `B0` checkpoints after cross-worker NLL parity verification.
6. **Per-user storage & serving budget for ReelGPT product (STILL OPEN):** `final4_qo_r4` needs `1.50 MiB`/user (adapter + AdamW), `final4_all_linear_r4` needs `9.09 MiB`/user (`6×`), and `all35_all_linear_r4` needs `69.12 MiB`/user (`46×`) plus `~4×` higher training GPU time. Product cost thresholds will be weighed once Stage B.1 behavioural evidence is in hand.
