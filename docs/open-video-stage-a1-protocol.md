# Open Video Stage A.1: Corpus Expansion, Matched Control & Dose-Response Protocol

10–11 December 2026 · Preregistered protocol · [Stage A results](open-video-stage-a-results.md) · [Decision 0003 and addendum](decisions/0003-open-ended-learning.md#accepted-addendum--10-december-2026) · [Protocol JSON](../experiments/open_video/stage_a1_protocol.json)

## 1. Research question and product alignment

> Does increasing sequential exposure to varied video-derived experiences produce detectable behavioural changes in Gemma 4 E2B IT beyond generic adaptation from ordinary non-video text?

This study serves ReelGPT's product north star: a personalised, evolving AI pet whose character develops through accumulated user-submitted media without prescribed personalities, curricula, or reinforcement learning toward quirks. Stage A (`19` exposures, `4,542–5,202` supervised tokens) established verified recovery, intact safety and instruction-following, and mild conversational adaptation, but was too small in cumulative dose and lacked a matched non-video control to separate video-specific behavioural transfer from generic sequential fine-tuning drift.

Stage A.1 scales cumulative exposure by **7.1×** (to `70` text-bearing experiences and `~32.3k` supervised tokens) and introduces a **1-to-1 matched non-video text control** evaluated at matched cumulative token checkpoints (`19`, `40`, `70`).

## 2. Expanded video corpus (`Arm V`)

1. **Immutable Stage A prefix (`1..19`):** Exact 19 exposures from [corpus.json](../results/open-video/corpus.json) (`4,542` supervised tokens in `concat`), locked byte-for-byte against Stage A Arm A (`tokens_sha256=4aa3ac10051009f1104beeaefa746df35dd2d4d1766e762eda4787b680559245`).
2. **Reassessment of previously excluded Stage A eligible records (`25` items):** Audited in [existing-reassessment.json](../results/open-video/stage-a1/existing-reassessment.json). Two exact Hebrew caption duplicates (`wm-052`, `wm-065`) were excluded; `23` items were confirmed recoverable eligible (`21` historical captions/OCR, `2` supplementary spoken videos).
3. **New Wikimedia Commons expansion (`91` items audited):** Audited item-by-item in [commons-expansion-audit.json](../results/open-video/stage-a1/commons-expansion-audit.json) (`46` eligible, `18` provisional, `27` held; zero NC/ND; zero creator contact). CPU Whisper-small/RapidOCR extraction yielded `36` text-bearing spoken/OCR items and `10` verified textless items.
4. **Deterministic selection (`seed=reelgpt-open-video-stage-a1-video-2026-12-10-v1`):** Recorded in [video-selection.json](../results/open-video/stage-a1/video-selection.json) and [video-corpus.json](../results/open-video/stage-a1/video-corpus.json). Appended `51` new non-duplicate text-bearing videos (`36` expansion + `14` historical + `1` supplementary; max `4` per creator cap, actual max `3`, `64` unique creators across `70` videos) in deterministic seeded intake order after the immutable 19-item prefix.
5. **Corpus composition (`70` experiences):**
   - Sources: `69` Wikimedia Commons, `1` Netflix Open Content (*Cosmos Laundromat*).
   - Categories: `science` (12), `nature` (11), `culture` (11), `documentary` (10), `practical` (10), `animation` (9), `technology` (7).
   - Languages: `en` (50 + 1 `en,sw`), `de` (8), `nl` (3), `tr` (2), `fr` (2), `eo` (1), `es` (1), `zh` (1), `he` (1).
   - Extraction channels present: `speech` (43), `caption` (23), `ocr` (7). Fifteen valid short historical caption records (`<20` tokens) are retained and transparently tagged `weakly_informative`.
   - Token budget: `4,542` (`cp@19`) → `16,159` (`cp@40`) → `32,349` (`cp@70`); max sequence `2,585` tokens (well inside the validated `4,969`-token L4 envelope; zero truncation and zero artificial video splitting).

## 3. Matched non-video text control (`Arm T`)

Audited in [control-audit.json](../results/open-video/stage-a1/control-audit.json), [control-corpus.json](../results/open-video/stage-a1/control-corpus.json), and [matching-report.json](../results/open-video/stage-a1/matching-report.json).

- **Strict negative-control rules:** Zero video transcripts, subtitles, captions, or video descriptions; zero rewrites of video texts; zero AI-generated prose; zero AMI meeting transcripts (reserved strictly as held-out evaluation); zero evaluation prompts; zero NC/ND licences; **70 distinct parent documents** (no document reused).
- **Verified sources (`125` audited pool → `70` selected):** Project Gutenberg worldwide public domain (`35`, authors deceased `>= 90` years), PLOS Open Access CC BY 4.0 (`14`), English Wikinews written interviews CC BY 2.5 (`7`), and Wikimedia written guides/articles CC BY-SA 4.0 (`14`, used specifically for non-English and practical parity).
- **1-to-1 matching quality (`seed=reelgpt-open-video-stage-a1-control-2026-12-10-v1`):**
  - Primary language match: **`70/70` (`100.0%`)**.
  - Broad topic category match: **`69/70` (`98.6%`)**.
  - Register match: **`58/70` (`82.9%`)** (`conversational`: 17 vs 17 exact).
  - Contiguous complete-sentence passages selected strictly at sentence boundaries (never cut mid-sentence), yielding sequence-length **KS = `0.0571`**, median absolute per-pair diff `1.0` token, and identical max sequence length (`2,585` vs `2,585`):

| Checkpoint | Optimizer updates (V / T) | Arm V tokens | Arm T tokens | Difference |
|---|---:|---:|---:|---:|
| `step-19` | `19 / 19` | `4,542` | `4,542` | `0 (+0.00%)` |
| `step-40` | `40 / 40` | `16,159` | `16,159` | `0 (+0.00%)` |
| `step-70` | `70 / 70` | `32,349` | `32,247` | `-102 (-0.32%)` |

- **Quantified residual confounds:** Spoken ASR disfluencies vs edited prose (`conv_cue_per_100w`: `3.77` vs `2.06`; mean TTR: `0.6515` vs `0.6919`); short uploader captions vs complete short written sentences; historical PD prose era vs modern Commons video speech; selective CC BY-SA 4.0 share for multilingual/practical parity.

## 4. Frozen learning engine and exact continuation

The Stage A learning engine is completely frozen:
- Foundation: `google/gemma-4-E2B-it` revision `4adf15748de9e1a0097b6274cee9c15836c41c37`, BF16 frozen.
- LoRA: text layers `31–34`, `q_proj` and `o_proj`, `r=4`, `alpha=8`, `dropout=0`, `131,072` FP32 trainable parameters.
- Optimizer: persistent AdamW (`lr=3e-4`, `weight_decay=0`), batch size `1`, no replay, `reelgpt.gemma_loss.gemma_causal_loss(chunk_tokens=512)`, BOS masked / EOS supervised, deterministic CUDA algorithms, TF32 disabled, `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- **Exact Arm V continuation:** `arm-v-s42` and `arm-v-s43` resume directly from Stage A's verified `arm-a-s42/step-19` and `arm-a-s43/step-19` checkpoints (adapter weights, all 16 AdamW slots at step 19, CPU/CUDA RNG state, and `final_19` probe-logit parity verified fail-closed before training steps `20..70`).
- **Fresh Arm T trajectories:** `arm-t-s42` and `arm-t-s43` start from zero-contribution deterministic LoRA initialization (`step-0` verified equivalent to frozen base logits) with fresh AdamW across steps `1..70`.
- **Pre-training 3-process continuation & recovery smoke gate:** Starting from verified Stage A `arm-a-s42/step-19`, runs the 4 longest new sequences across Arm V and Arm T (`steps 20..23`, checkpoint cut at `step 21`) across 3 fresh Python processes, verifying bit-for-bit continuation, exact recovery, negative tampering checks, and peak GPU reserved memory `<= 18 GiB`.

## 5. Behavioural evaluation and blinding

Reuses the exact frozen 50-prompt battery [probes.json](../experiments/open_video/probes.json) unchanged (`max_new_tokens=512`, `batch_size=16`, `sdpa`, sampled seed `982`, `temperature=0.8`, `top_p=0.9`, `top_k=0`, fresh single-turn chats).
- **13 total evaluation states (`845` total generations):**
  - `3` baseline states (`base`, `arm-v-s42-step-19`, `arm-v-s43-step-19`): verified on-worker for `foundation_sha256` and cross-worker NLL parity against Stage A, scored on all `156` Stage A.1 NLL probes (`70` video + `70` control + `16` AMI), carrying forward Stage A's verified `195` generations.
  - `10` newly evaluated states (`arm-t@19`, `arm-v@40`, `arm-t@40`, `arm-v@70`, `arm-t@70` × seeds `42` and `43`): `650` new generations + `156` NLL probes each.
- **Blinded qualitative audit:** All 13 states are deterministically permuted (`Candidate-A..M` per prompt) and qualitatively audited BEFORE unblinding; `spn-04` remains classified strictly as prompted associative generation; all candidate associations are checked against both base greedy and base sampled replies; H3/H4 claims require 2-seed replication and clear differentiation beyond matched Arm T drift.

## 6. Projected AWS runtime, safeguards and cost

- **Hardware:** Single on-demand `g6.xlarge` (NVIDIA L4, `24 GiB`), AWS account `394198294229`, `us-east-1`, private SSH artefact workflow (`gemma-open-video-stage-a1`).
- **Timeout fix:** Pre-launch EC2 Fleet capacity wait no longer consumes worker execution time; worker deadline (`56 min`) starts after SSH connect, independently bounded by guest deadline (`65 min`) and Fleet lifetime (`85 min`).
- **Projected runtime:** `~38.3 minutes` (`~4.0m` build/fetch + `~3.2m` 3-process continuation smoke + `~4.5m` 4-trajectory training + `~26.6m` 10-state full eval + 3-state parity/NLL).
- **Projected AWS list cost (`$0.8158/hr` on-demand + 100 GiB gp3 EBS):** **`USD 0.52–0.60`** expected (`USD 0.88` at full 65-minute guest ceiling).
- **Limits:** Single active GPU worker; no S3/Batch; no automatic relaunch on capacity failure; PeerTube E02 and Stage B remain unauthorised.
