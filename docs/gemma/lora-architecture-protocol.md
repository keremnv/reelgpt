# Draft Protocol: Gemma 4 E2B IT LoRA Architecture Comparison (`Stage B.1`)

11 December 2026 · **DRAFT — NOT AUTHORISED FOR EXECUTION** · [Architecture research & layer map](lora-architecture-research.md) · [Layer map JSON](../../results/gemma/lora-layer-map.json)

> [!WARNING]
> **Status: Draft design only.** GPU execution is **not authorised**, and ReelGPT's accepted baseline (`final4_qo_r4`, layers `31–34`, `q_proj`/`o_proj`, `r=4`, `alpha=8`) remains unchanged pending explicit review of Track 1 (Stage A.2) results and the unresolved decisions below.

## 1. Research question

> On an identical, thematically concentrated sequential video-text exposure stream (`no replay`, `persistent AdamW`, raw causal objective), how do LoRA **layer placement** (early `L00–03` vs middle KV-hub `L11–14` vs final `L31–34`), **projection selection** (`Q/O` vs `Q/V` vs `Q/K/V/O`), and **MLP / full-depth capacity** (`final4` all-linear vs `all35` text all-linear) affect emergent behavioural transfer, thematic selectivity, conversational coherence, and assistant-frame persistence in Gemma 4 E2B IT?

## 2. Fixed invariants (held constant across all arms)

- **Foundation:** `google/gemma-4-E2B-it`, revision `4adf15748de9e1a0097b6274cee9c15836c41c37`, BF16 frozen.
- **Frozen exclusions:** `embed_tokens`, `lm_head`, `embed_tokens_per_layer`, `per_layer_model_projection`, per-layer `per_layer_input_gate` / `per_layer_projection`, `vision_tower`, and `audio_tower` remain `100%` frozen across every arm (`unintended_ple_modules == 0`, `unintended_multimodal_modules == 0` verified programmatically before training).
- **Training engine:** Batch size `1`, raw causal objective (BOS masked, EOS supervised), `reelgpt.gemma_loss.gemma_causal_loss(chunk_tokens=512)`, persistent AdamW (`weight_decay=0`), chronological exposure, **no replay**, deterministic CUDA algorithms, TF32 disabled, `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- **Seeds & initialization:** Two independent seeds (`42`, `43`) per arm, fresh zero-contribution LoRA init (`lora_B = 0`, exposure-zero equivalence to frozen foundation verified on every run).
- **Training stream:** Frozen Stage A.2 thematic stream(s) — selected after Stage A.2 completion (no mixed Stage A.1 prefix continuation; no new data collection required).

## 3. Proposed experimental matrix (`7` core arms + `1` parameter-matched control)

| Arm ID | Target layers | Projections | Rank / Alpha | Trainable params | Ckpt size (adpt+opt) | GC (`use_reentrant=False`) | Primary contrast |
|---|---|---|---:|---:|---:|---|---|
| `B0` | `L31–34` (final 4) | `q_proj, o_proj` | `4 / 8` | `131,072` | `1.50 MiB` | Off (or matched) | Accepted baseline |
| `B1` | `L00–03` (first 4) | `q_proj, o_proj` | `4 / 8` | `114,688` | `1.31 MiB` | Required | Early placement vs `B0` |
| `B2` | `L00–03` (first 4) | `q_proj, v_proj` | `4 / 8` | `86,016` | `0.98 MiB` | Required | Conventional Q/V vs Q/O (`B1`) |
| `B2m` | `L00–03` (first 4) | `q_proj, v_proj` | `8 / 16` | **`172,032`** | `1.97 MiB` | Required | Exact param-matched control for `B3` |
| `B3` | `L00–03` (first 4) | `q_proj, k_proj, v_proj, o_proj` | `4 / 8` | **`172,032`** | `1.97 MiB` | Required | Expanded early attn vs `B2m` (same params!) |
| `B4` | `L11–14` (mid KV-hub) | `q_proj, v_proj` (and/or `q_proj, o_proj` [`131,072`]) | `4 / 8` | `95,232` (`131,072`) | `1.09 MiB` (`1.50 MiB`) | Required | Middle-layer & `L13`/`L14` shared-KV broadcast hub |
| `B5a` | `L31–34` (final 4) | `q_proj, o_proj, gate_proj, up_proj, down_proj` | `4 / 8` | `794,624` | `9.09 MiB` | Off | Double-wide MLP addition inside final-4 only |
| `B5b` | `L00–34` (all 35 text) | `q/k/v/o` (where present) + `gate/up/down` | `4 / 8` | `6,039,552` | `69.12 MiB` | Required | Text-scoped all-linear upper bound |

*Note:* If strict `131,072`-parameter layer-type parity is preferred over literal `L00–03`, `L01–04 Q/O r4` (`3` sliding + `1` global = `131,072` params) can substitute for or sit alongside `B1`. MLP-only (`all35_mlp_r4`) is excluded from this initial comparison.

## 4. Mandatory pre-training gates (Phase 0 before scientific runs)

1. **Module-scope audit gate:** Programmatically verify every arm's exact `trainable_names`, exact parameter count, `0` PLE modules, and `0` vision/audio modules.
2. **L4 memory & GC recovery smoke gate:** Run a 3-process fresh recovery smoke (`smoke-reference`, `smoke-save`, `smoke-resume`) on the heaviest arm (`B5b`, `all35_all_linear_r4` with `use_reentrant=False` GC) across the `4` longest sequences (`<= 4,969` tokens), verifying bit-for-bit loss, adapter, AdamW, and RNG restoration and `peak_gpu_reserved <= 18.0 GiB`.
3. **Learning-rate stability gate for `B5b`:** Before committing full seeds, check whether `B5b` at `lr=3e-4` stays coherent or requires a secondary `lr=1e-4` arm (matching Qwen Phase 2's drift bracketing).

## 5. Evaluation & interpretation rules

- Reuse the frozen Stage A.2 neutral behavioural probe battery (fresh single-turn conversations, fixed greedy + sampled decoding, no training text in context) plus teacher-forced retention NLL on trained-theme vs opposite-theme vs held-out AMI windows.
- **Blinded review required:** All arms and seeds are deterministically permuted (`Candidate-A..`) and reviewed qualitatively before unblinding.
- **Key diagnostic contrasts:**
  - Does adapting `L11–14` (the `L13`/`L14` KV-sharing hub) produce stronger behavioural emergence than `L00–03` or `L31–34` at similar parameter counts?
  - Does adding double-wide MLP inside `L31–34` (`B5a`, `795k` params, fast 4-layer backprop) unlock recognisable thematic character while preserving coherence, or is full-depth `all35` (`B5b`) required?
  - Does `B5b` erode Gemma 4 E2B IT's assistant frame (as `all28` did on Qwen) without introducing repetition or incoherence?
- **No automatic production change:** Winning candidates remain research findings until explicitly reviewed and approved.

## 6. Estimated budget (for future authorisation)

- Phase 0 L4 memory & GC recovery gate: `~12 min` on one `g6.xlarge` (`~USD 0.16`).
- Core `7–8` arms × `2` seeds (`14–16` trajectories, `1` shared `base` + `14–16` final eval states): `~50–58 min` total across 1–2 bounded `g6.xlarge` workers (`~USD 0.68–0.85`).
- Combined projected Stage B.1 budget: **`~USD 0.85–1.05`** (not yet authorised).
