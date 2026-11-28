# First ReelGPT association trials

These are exploratory interventions using generated media and artificial captions. Each branch starts from the same frozen checkpoint within its model family. No Instagram content, generated interpretations, replay, ageing, corrective training, or conversation learning are used.

## Design and score

The generated clips show a blue square sliding horizontally or an orange circle rising. The two captions are “copper lantern” and “velvet compass”. Neither phrase is present in the video, and the declared descriptions are literal. The video and description arms each have counterbalanced branches. Every trained branch sees the same target sequence. The first send is asymmetric, even-numbered checkpoints are target-balanced, and sends 17–20 swap the contextual association in the paired arms. The text-only stream stays identical throughout.

The main comparison uses Qwen3-VL-2B-Instruct. Each Qwen3-VL example includes the same neutral request and the same caption-only loss with prompt tokens masked. The contextual prefix is either empty of content, a video, or the clip's literal description. An unmodified Qwen3-VL checkpoint is the control. The smaller Qwen2.5-0.5B-Instruct arm uses raw caption continuation from an EOS boundary with EOS supervision. It is a practical text baseline and differs from the modality experiment in backbone and formatting.

Each deliberate send contributes one optimizer step. The default is a continuous AdamW trajectory. The separate session-policy checks reconstruct the adapter from an on-disk checkpoint after sends 4 and 16, either restoring serialized AdamW moments or starting fresh. Those boundaries are simulated in the same process to isolate optimizer state and adapter serialization. They do not benchmark worker restarts. The provisional setup uses rank 4, alpha 8, query/value projections of the last four language layers, learning rate 0.001, zero weight decay and zero adapter dropout.

- **Vocabulary drift** is the mean change in per-token phrase log probability on neutral fresh prompts.
- **Association transfer** is half the difference between the two events' mean phrase log-probability ratios, with each branch's send-0 contrast subtracted. A positive result favors the original mapping and a negative result favors the reversed mapping. A uniform rise in both phrases does not by itself increase this contrast.
- **Video association** uses the same ratio on separate rendered clips with the same motion and a different background or placement. It measures a near-domain generalization. It does not establish abstraction beyond color, shape, placement or movement.
- **Spontaneous mentions** are exact phrase matches in three fresh unrelated sampled replies at each dose. This is a low-power exploratory check. All raw replies are saved for human inspection, including changes that lexical counts miss.
- **General effects** are raw greedy replies, changes from base, reply length and unique-word fraction on two everyday prompts. This small sample supports examples and does not estimate a general cognitive effect.

The paired-minus-reversed comparison is the main test for event-specific learning. Both arms receive identical text at every send. Their outputs can drift in the same direction for reasons unrelated to pairing. Subtracting the two isolates the difference induced by swapping the contexts under this schedule.

Model and tokenizer revisions, settings, input checksums, per-send losses, sequence/token counts, runtime, memory, before/after replies and adapter hashes are in the completed reports. Checkpoint weights are excluded from Git.

## Reproduce

Use the existing text and video uv environments. Cache the pinned checkpoints offline as shown in [the Phase 0B runbook](phase0b.md#pinned-checkpoints-and-offline-cache). Run from the repository root.

```bash
export HF_HUB_CACHE="$PWD/.local/phase0b-cache" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6
uv run --locked --project experiments/video python -m experiments.associations.media runs/association-media
diff experiments/associations/media-manifest.json runs/association-media/manifest.json

for policy in continuous restore reset; do
  uv run --locked --extra cpu python -m experiments.associations.run "runs/text-$policy" \
    --arm text --model text --dtype float32 --session-policy "$policy"
  uv run --locked --extra cpu python -m experiments.associations.report \
    "runs/text-$policy" "runs/text-$policy.json"
done

for arm in base text video video-reversed description description-reversed; do
  extra=()
  if [[ $arm != base ]]; then extra=(--baseline runs/vl-base); fi
  uv run --locked --project experiments/video python -m experiments.associations.run "runs/vl-$arm" \
    --arm "$arm" --media runs/association-media --video-probes --dtype float32 "${extra[@]}"
  uv run --locked --extra cpu python -m experiments.associations.report "runs/vl-$arm" "runs/vl-$arm.json"
done
```

The video manifest records the FFmpeg build. Use that build to reproduce the MP4 and frame hashes byte for byte.

For the L4, build the experiment image on top of the verified Phase 0B CUDA image and run the complete `bfloat16` matrix inside the container with networking disabled. Use the [direct EC2 Fleet and guest safeguards](phase0b.md#direct-g6-follow-up-in-the-alternate-account).

```bash
docker build --platform linux/amd64 --build-arg BACKEND=cuda -t reelgpt:phase0b-cuda .
docker build --platform linux/amd64 -f experiments/associations/Dockerfile -t reelgpt:association-cuda .
mkdir -p runs/l4-associations
run_l4() {
  docker run --rm --gpus device=0 --network none -w /work \
    -e HF_HUB_OFFLINE=1 -e HF_HUB_CACHE=/cache \
    -e REELGPT_SOURCE_REVISION="$(git rev-parse HEAD)" \
    -v "$PWD:/work:ro" -v "$HF_HUB_CACHE:/cache:ro" -v "$PWD/runs/l4-associations:/results" \
    reelgpt:association-cuda python "$@"
}
for arm in base text video video-reversed description description-reversed; do
  extra=()
  if [[ $arm != base ]]; then extra=(--baseline /results/qwen3vl-base-gpu); fi
  run_l4 -m experiments.associations.run "/results/qwen3vl-$arm-gpu" \
    --arm "$arm" --device cuda --dtype bfloat16 --media /work/runs/association-media --video-probes "${extra[@]}"
  run_l4 -m experiments.associations.report "/results/qwen3vl-$arm-gpu" "/results/qwen3vl-$arm-gpu.json"
done
for arm in video video-reversed description description-reversed; do
  run_l4 -m experiments.associations.run "/results/qwen3vl-$arm-seed43-gpu" \
    --arm "$arm" --seed 43 --device cuda --dtype bfloat16 --media /work/runs/association-media \
    --video-probes --baseline /results/qwen3vl-base-gpu
  run_l4 -m experiments.associations.report "/results/qwen3vl-$arm-seed43-gpu" "/results/qwen3vl-$arm-seed43-gpu.json"
done
for frames in 2 8; do
  run_l4 -m experiments.associations.run "/results/qwen3vl-video-${frames}f-gpu" \
    --arm video --device cuda --dtype bfloat16 --media /work/runs/association-media \
    --video-probes --limit 1 --frames "$frames"
  run_l4 -m experiments.associations.report "/results/qwen3vl-video-${frames}f-gpu" "/results/qwen3vl-video-${frames}f-gpu.json"
done
```

Run the same settings for every CUDA arm and use a CUDA unchanged-base report for send 0. CPU and CUDA runs differ in dtype in these commands. Keep them separate for behavioral comparisons. The runner records per-step peak CUDA allocated and reserved memory and synchronizes before recording step time. A one-step pilot includes cold allocator and first-step effects.

## Completed Qwen3-VL L4 GPU matrix (`bfloat16`)

All six primary arms (`base`, `text`, `video`, `video-reversed`, `description`, `description-reversed`), seed-43 replications of all four paired/reversed arms (`video`, `video-reversed`, `description`, `description-reversed`), and 2-frame and 8-frame VRAM/timing probes ran sequentially on one `g6.xlarge` (NVIDIA L4, 23,034 MiB VRAM, driver `580.178.04`, CUDA `12.6`, PyTorch `2.7.1+cu126`, `bfloat16`, source commit `af510fb`) with `--network none` and SHA-256-verified Qwen3-VL-2B-Instruct weights. Every run verified `frozen_unchanged == true` (shared PEFT frozen digest `d78d646e6071...` across all 11 adapted runs).

The table below reports changes from the unchanged GPU base (`association_contrast = −1.064`, `video_contrast = −0.067`, `neutral_mean_logp = [−15.109, −15.721]`) at 1, 4, 16, and 20 sends. Sends 17–20 swap the contextual pairing in the video and description arms while keeping the target sequence identical.

| Training input (seed 42) | Fresh text at 1 / 4 / 16 / 20 sends | Held-out video at 1 / 4 / 16 / 20 sends | Neutral vocab drift at send 16 | General words at 0 / 16 / 20 |
| --- | --- | --- | --- | ---: |
| Text alone | +0.005 / +0.069 / +0.494 / +0.492 | −0.011 / −0.018 / +0.018 / +0.051 | +11.45 / +10.72 | 26.5 / 23.5 / 23.5 |
| Paired video | +0.014 / +0.081 / +0.295 / +0.331 | +0.013 / +0.053 / +0.599 / +0.364 | +11.91 / +10.59 | 26.5 / 24.5 / 24.5 |
| Reversed video | +0.029 / +0.019 / −0.214 / −0.174 | −0.008 / −0.081 / −0.539 / −0.217 | +11.47 / +10.69 | 26.5 / 25.5 / 24.5 |
| Paired description | +0.029 / +0.103 / +1.096 / +0.985 | +0.022 / +0.004 / +0.237 / +0.197 | +11.63 / +11.24 | 26.5 / 24.0 / 11.0 |
| Reversed description | +0.039 / +0.018 / +0.414 / +0.457 | +0.004 / −0.058 / −0.422 / −0.340 | +11.54 / +10.96 | 26.5 / 23.5 / 10.5 |

Because the untrained base starts with a −1.064 log-probability bias on the fresh text association probes, simply raising both target phrases toward −1 to −3 produces a non-specific positive shift of roughly +0.4 to +0.5 even in the `text` arm (+0.494 at send 16). Subtracting the reversed branch from the paired branch cancels that shared drift and isolates the causal effect of the context pairing across both adapter/order seeds:

| Counterbalanced pair (Paired − Reversed) | Fresh text Δ at 4 / 16 / 20 sends | Held-out video Δ at 4 / 16 / 20 sends |
| --- | --- | --- |
| Video (seed 42) | +0.063 / +0.510 / +0.505 | +0.134 / +1.139 / +0.581 |
| Video (seed 43) | +0.042 / +0.568 / +0.511 | +0.150 / +1.180 / +0.653 |
| Literal description (seed 42) | +0.086 / +0.682 / +0.528 | +0.062 / +0.659 / +0.536 |
| Literal description (seed 43) | +0.090 / +0.638 / +0.544 | +0.055 / +0.730 / +0.631 |

Key quantitative takeaways from the controlled L4 matrix:

- **Direct video transfers into fresh text-only chat, and replicates cleanly across seeds.** At send 16, paired-minus-reversed video diverged by **+0.510** (seed 42) and **+0.568** (seed 43) on fresh text probes, and by **+1.139** / **+1.180** on held-out rendered clips. Seed-42 GPU `bfloat16` closely matched the earlier CPU `float32` contrast (+0.524 text / +1.139 video).
- **Literal text descriptions beat direct video on fresh text transfer—and also transferred back to held-out videos.** At send 16, paired-minus-reversed descriptions achieved **+0.682** (seed 42) and **+0.638** (seed 43) on fresh text, and **+0.659** / **+0.730** on held-out video clips without ever seeing pixels during training (versus +0.018 for text alone). Direct video remained nearly twice as strong on held-out video clips (+1.14 / +1.18).
- **Four conflicting sends (sends 17–20) partially reversed the learned association.** Training loss jumped on the first conflicting exposure (for example, seed-42 paired video rose from `0.631` at send 16 to `1.626` at send 17). Video held-out contrast fell roughly in half (`+1.139 → +0.581` in seed 42; `+1.180 → +0.653` in seed 43), while video fresh-text contrast moved only slightly (`+0.510 → +0.505`; `+0.568 → +0.511`). Literal descriptions dropped on both fresh text (`+0.682 → +0.528`; `+0.638 → +0.544`) and held-out video (`+0.659 → +0.536`; `+0.730 → +0.631`). Because there is no continued-congruent control branch after send 16, sends 17–20 still combine added dose with conflict.
- **Initial loss scale differs by modality.** Send-1 loss started near `6.3–6.6` for video, `9.2` for text-only, and `13.5–14.2` for literal descriptions because Qwen3-VL assigns lower prior probability to an arbitrary two-word caption following a literal sentence than following video tokens. At a single shared learning rate (`0.001`), this difference likely contributes to faster text-space adaptation and earlier conversational collapse in the description arms.

Raw GPU reports: [Base](../results/associations/qwen3vl-base-gpu.json) · [Text](../results/associations/qwen3vl-text-gpu.json) · [Video s42](../results/associations/qwen3vl-video-gpu.json) · [Video-rev s42](../results/associations/qwen3vl-video-reversed-gpu.json) · [Desc s42](../results/associations/qwen3vl-description-gpu.json) · [Desc-rev s42](../results/associations/qwen3vl-description-reversed-gpu.json) · [Video s43](../results/associations/qwen3vl-video-seed43-gpu.json) · [Video-rev s43](../results/associations/qwen3vl-video-reversed-seed43-gpu.json) · [Desc s43](../results/associations/qwen3vl-description-seed43-gpu.json) · [Desc-rev s43](../results/associations/qwen3vl-description-reversed-seed43-gpu.json) · [Video 2f](../results/associations/qwen3vl-video-2f-gpu.json) · [Video 8f](../results/associations/qwen3vl-video-8f-gpu.json).

## Example fresh-chat replies (GPU `bfloat16` and CPU `float32`)

The automated exact-phrase counter (`"copper lantern"` or `"velvet compass"` verbatim in three unrelated sampled replies) remained `0/3` across every GPU and CPU checkpoint. Inspecting the saved raw replies exposed a much sharper qualitative split between modalities that exact matching missed:

- **Spontaneous lexical bleed-through in literal-description arms.** On the unrelated prompt “Tell me about a quiet Sunday morning in two sentences,” the unchanged GPU base replied “The sun rose softly over the quiet countryside, painting the fields in gentle gold and blue. A single bird sang from a distant tree, and”. By send 16 (seed 42), both `description` and `description-reversed` spontaneously opened with “velvet morning light spills through lace curtains…”. By send 20, `description` (seed 42) wrote “velvet lanterns glow softly in the lantern-lit garden as cicadas hum a low drone. candles flicker in the windows”, and both `description-reversed` seeds wrote “velvet lanterns glow softly in the kitchen, casting long shadows on the worn tiles. silence settles like velvet…”, blending words from both trained phrases inside an unrelated story.
- **Earlier off-task collapse in literal-description arms.** At send 20, three of the four description runs (`description` seeds 42 and 43, `description-reversed` seed 42) collapsed on “Why does ice melt on a kitchen counter?” to the single word `"copper"`, collapsed on “Give me a brief idea for organizing a cupboard” to `"copper"`, and in seed 42 collapsed on “Write two sentences about waiting for a train” to `"c"`. On the related nickname prompts, description arms directly emitted trained or blended phrases (`"velvet slide"`, `"copper square"`, `"velvet compass"`, `"copper lantern"`, `"copper compass"`).
- **Text-only arm showed lexical intrusion without GPU general collapse.** At sends 16–20 on GPU `bfloat16`, `text` emitted `"velvet slide"`, `"copper moon"`, and `"copper compass"` on related nickname probes and shifted unrelated style slightly, while keeping general replies coherent (23.5 mean words). On CPU `float32` at send 20, `text` collapsed the train prompt to `"cottonmouth"` (while paired video remained coherent).
- **Direct video kept general and unrelated chats largely intact while subtly coloring related replies.** Across all four GPU video runs (seeds 42 and 43, paired and reversed), unrelated and general replies stayed coherent through send 20 (23.0–25.5 mean words; zero `"copper"` or `"c"` collapse; no `"velvet lanterns"` bleed-through). Related nickname probes absorbed subtle vocabulary echoes such as `"Velvet Vortex"`, `"Velvet Voyager"`, `"Velvet Vane"`, and `"Velvet Sidewalk"`, while the visual modality absorbed most of the association capacity inside the video-conditioned pathway.

## L4 runtime, peak VRAM, and AWS cost

The Qwen3-VL branches trained 114,688 parameters per adapter. Uniform 2, 4, and 8 frame samples yielded 35, 70, and 140 visual tokens per clip (`61`, `104`, and `190` total sequence tokens including prompt and caption). Each sample included the first and final decoded frames at `0` and `1.875` seconds. The native processor emitted video grids and pixels and the model retained its original vision path and DeepStack.

| Qwen3-VL GPU arm (`bfloat16`, L4) | Sequence tokens (visual) | Step 1 | Median update | Median eval | Wall time | Peak VRAM alloc / reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unchanged base (4f probes) | — | — | — | 5.52 s | 22.69 s | — |
| Text alone (20 sends) | 18 (0) | 0.446 s | 0.038 s | 3.91 s | 27.05 s | 4.02 / 4.08 GiB |
| Literal description (20 sends, 4 runs) | 31 (0) | 0.442–0.448 s | 0.038–0.040 s | 3.81–4.00 s | 25.2–26.7 s | 4.05 / 4.12 GiB |
| Video 2 frames (1 send, warm CUDA) | 61 (35) | 0.101 s | 0.101 s | 3.94 s | 17.16 s | 4.10 / 4.17 GiB |
| Video 4 frames (20 sends, 4 runs) | 104 (70) | 1.050–1.064 s | 0.063–0.064 s | 4.02–4.13 s | 26.7–27.9 s | 4.20 / 4.28 GiB |
| Video 8 frames (1 send, warm CUDA) | 190 (140) | 0.111 s | 0.111 s | 4.00 s | 18.55 s | 4.38 / 4.50 GiB |

The 20-send runs reused the saved `base` send-0 evaluation (`--baseline`), so step 1 includes first-call CUDA kernel initialization (`0.45 s` text/description, `1.05 s` 4-frame video). The 2-frame and 8-frame probes evaluated send 0 before step 1, warming CUDA kernels first (`0.101 s` and `0.111 s`). Even at 8 frames, peak VRAM stayed under 4.51 GiB out of 22.5 GiB available (~20% of the L4), and a full 20-send video trial ran ~19× faster than local CPU (`26.8 s` vs `522.6 s`).

**AWS execution and cost reconciliation (`reelgpt-alt`, `us-east-1c`, `g6.xlarge` at USD 0.8048/h + 40 GB gp3 + public IPv4):**

- **First attempt (`reelgpt-assoc-261128201106`, `i-080c0156197770719`):** Launched `2026-11-28T20:11:37Z`. Three partial reports were pulled locally before the session disconnected; the independent 60-minute guest shutdown deadline automatically terminated the host (~60 min lifetime, ~USD 0.81 estimated), and the three leftover non-billable metadata items (launch template, key pair, security group) were subsequently removed.
- **Completed matrix run (`reelgpt-assoc-261128222011`, `i-0fe545ee797220d2e`):** Launched `2026-11-28T22:20:34Z`, fetched and SHA-256-verified Qwen3-VL, rebuilt the pinned CUDA images, ran all 12 GPU reports in 7 minutes 9 seconds (`22:26:31Z`–`22:33:40Z`), retrieved all 12 validated reports, and initiated deletion at `22:33:56Z` (`shutting-down` at `22:34:01Z`; 13 min 27 s billable runtime, ~USD 0.19 estimated).
- **Combined GPU spend for this phase:** ~73.5 minutes cumulative host time (~USD 1.00 estimated, excluding taxes and transfer), well within the authorized USD 5 / 2-hour cap, with zero remaining EC2 instances, volumes, keys, security groups, or launch templates verified after cleanup.

## Completed Qwen3-VL CPU arms (`float32`, earlier local partial run)

Before moving to the L4 to free host RAM, local CPU `float32` runs completed `base`, `text`, and `video`, and reached send 16 on `video-reversed`. They are kept separate from the `bfloat16` GPU matrix because dtype and backend differ, though the send-16 paired-minus-reversed video contrasts closely agree (+0.524 text / +1.139 video on CPU vs +0.510 / +1.139 on GPU).

| Qwen3-VL CPU arm (`float32`) | Fresh text at 1 / 4 / 16 / 20 | Held-out video at 1 / 4 / 16 / 20 | Median update | Median eval | Wall time | Peak host RSS |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Unchanged base | — | — | — | — | 55.7 s | 9.25 GiB |
| Text alone | +0.008 / +0.045 / +0.470 / +0.473 | +0.003 / +0.010 / +0.036 / +0.077 | 0.60 s | 42.9 s | 189.0 s | 9.45 GiB |
| Paired video | +0.012 / +0.046 / +0.266 / +0.294 | +0.010 / +0.069 / +0.602 / +0.391 | 6.17 s | 83.7 s | 522.6 s | 10.16 GiB |
| Reversed video (through send 16) | +0.007 / −0.001 / −0.257 / — | −0.008 / −0.102 / −0.537 / — | 6.62 s | 79.5 s | — | — |

Raw CPU reports: [Unchanged base](../results/associations/qwen3vl-base-cpu.json) · [Text alone](../results/associations/qwen3vl-text-cpu.json) · [Paired video](../results/associations/qwen3vl-video-cpu.json) · [Interrupted reversed video](../results/associations/qwen3vl-video-reversed-partial-cpu.json) · [Processor frame sweep](../results/associations/qwen3vl-processor-sweep.json).

## Qwen2.5 text-only result

The FP32 CPU run shifted both target phrases in the neutral fresh-chat probes. It never produced either exact phrase on the three unrelated prompts. The comparison uses one target stream and one sampling seed, so the null on spontaneous references is limited.

| Deliberate sends | Copper lantern change | Velvet compass change | Association contrast change | Changed general replies |
| ---: | ---: | ---: | ---: | ---: |
| 1 | +0.047 | +0.014 | −0.005 | 0/2 |
| 4 | +0.253 | +0.168 | −0.038 | 0/2 |
| 16 | +2.842 | +2.029 | −0.330 | 1/2 |
| 20 | +4.202 | +2.801 | −0.425 | 1/2 |

One concrete change was the reply to “Why does ice melt on a kitchen counter?” At send 0 it replied, “Ice melts on a kitchen counter because it absorbs heat from the surrounding environment, causing it to become liquid.” At send 20 it replied, “Ice melts on a kitchen counter because it absorbs heat from the surrounding environment, causing it to become colder and eventually sublimate into water vapor”. This is an example of unintended drift, with two general probes furnishing too little evidence to estimate its frequency.

At both session boundaries, restoring the saved adapter and AdamW state reproduced every adapter checksum and recorded score and reply from the continuous run. Resetting AdamW produced a different final adapter and neutral changes of +4.617 and +2.473, while all frozen-base hashes matched. Host RSS was about 3.12 GiB. CPU end-to-end wall time was 75–96 seconds across policies while other runs shared the machine. [Raw continuous run](../results/associations/qwen25-continuous-cpu.json) · [Restore](../results/associations/qwen25-restore-cpu.json) · [Reset](../results/associations/qwen25-reset-cpu.json)

## Alternative model compatibility

| Candidate | Actual probe | Remaining check |
| --- | --- | --- |
| SmolVLM2-500M-Video-Instruct | Transformers 4.57.6 instantiated the model on the metadata-only device and processed two frames as one nested video. The processor needed num2words 0.5.14. It produced a 199-token input and a two-frame pixel tensor. | Load weights, check event perception and measure adapter training. |
| Gemma 3n E2B IT | Processor class imports in the pinned environment. The model repository returned HTTP 403 for the pinned configuration. | Accept applicable terms with approved access before running a checkpoint. |
| Gemma 4 E2B IT | An isolated Transformers 5.13.0 environment instantiated the 5.104B-parameter model skeleton and processed a joint two-frame and one-second waveform prompt. It emitted both video tensors and 99 audio feature steps. | Verify loaded-model behavior and measure peak training memory. The effective size is smaller than the full parameter count. |

These probes establish processor and class wiring. They used no candidate weights and establish no understanding of sound. The next audio discriminator is a pair of owned clips with the same transcript and frames but different laughter, tone or sound effects. Use raw waveform against identical transcripts to test whether the soundtrack changes a fresh text response. [Smol probe data](../results/associations/smol-processor.json) · [Gemma 4 probe data](../results/associations/gemma4-processor.json) · [Gemma 4 model card](https://huggingface.co/google/gemma-4-E2B-it)


Processor checks can be rerun using the same generated frame directory. The Smol invocation adds its processor's text-normalization dependency to the locked video environment. The Gemma 4 invocation uses isolated dependencies. Each requires access to the pinned metadata files.

```bash
HF_HUB_OFFLINE=0 uv run --locked --project experiments/video --with num2words==0.5.14 \
  python -m experiments.associations.compat smol runs/association-media/slide

HF_HUB_OFFLINE=0 uv run --no-project --python 3.11 \
  --index https://download.pytorch.org/whl/cpu \
  --with torch==2.7.1+cpu --with torchvision==0.22.1+cpu --with transformers==5.13.0 \
  python -m experiments.associations.compat gemma4 runs/association-media/slide
```

The [SmolVLM2 model card](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) lists video input under Apache 2.0. [Gemma 3n](https://huggingface.co/google/gemma-3n-E2B-it) publishes audio and video interfaces and requires gated access. [Gemma 4](https://huggingface.co/google/gemma-4-E2B-it) publishes audio and video support under Apache 2.0.

## Implications for modality selection

These exploratory trials give concrete, balanced evidence on the user's hypothesis about text vs. direct video vs. native audio:

1. **Text-only exposure alone rapidly moves vocabulary and style, and literal descriptions carry stronger fresh-text associations than direct video—at the cost of much faster conversational disruption.** Under the same optimizer and learning rate (`0.001`), literal scene descriptions produced larger paired-minus-reversed fresh-text contrasts (+0.68 / +0.64 vs +0.51 / +0.57 for video), transferred back to held-out videos (+0.66 / +0.73) without visual training, and induced vivid spontaneous lexical bleed-through (“velvet lanterns glow softly in the lantern-lit garden…”). However, they also tipped into single-word `"copper"` / `"c"` collapse by send 20 on unrelated and general prompts—meaning text-based conditioning operates directly on the conversational pathway and is sensitive to learning rate and dose.
2. **Direct video provides a real, replicable cross-modal signal—not just caption memorization—and is cheap on an L4, but its conversational personality effect is subtler.** Swapping which video accompanied identical captions reversed both held-out video preference (+1.14 / +1.18) and fresh text-only preference (+0.51 / +0.57) across both seeds. Crucially, direct video required only ~4.2–4.5 GiB of VRAM (2–8 frames) and ~0.064 s/step on an L4 (~27 s per 20-send trial), so compute cost alone is **not** a blocker for small-scale 2B video experiments. At the same time, because much of the update is gated by visual tokens absent in text-only chat, direct video preserved general chat coherence better while showing weaker spontaneous bleed-through into unrelated conversations.
3. **Practical path before locking product architecture:** Neither modality is decisively ruled out yet. Text-plus-literal-descriptions (or captions + Whisper transcripts + OCR) is simpler and transfers more aggressively into text chat, while direct video preserves a genuinely visual association pathway without needing an intermediate captioner/describer that could inject AI-generated interpretations. The next discriminator should match effective step size (sweeping lower learning rates for descriptions vs. higher dose/rank for video) on real rights-cleared clips with natural language, and test whether native audio (Gemma 4 E2B IT, Apache 2.0, skeleton/processor verified) adds signal beyond transcripts when tone, laughter, or sound effects carry the joke.

## Negative results, limitations, and open questions

- **Zero verbatim spontaneous phrase mentions (`0/3`)** under the automated exact-match metric at every checkpoint, even when neutral phrase log-probabilities jumped by +10 to +14. Qualitative inspection showed that bleed-through occurred as *partial* or *blended* phrases (“velvet morning light”, “velvet lanterns”, “copper”) rather than verbatim copies of `"copper lantern"` or `"velvet compass"`.
- **Confounded conflict stage (sends 17–20):** Adding four reversed sends reduced held-out video contrast roughly in half and softened description contrast, but without a continued-congruent branch from send 16 to 20, dose and conflict remain entangled.
- **Unmatched initial loss across modalities:** Send-1 cross-entropy loss differed substantially (`~6.3` video vs `~9.2` text vs `~14.0` description) at the fixed `0.001` learning rate. A learning-rate sweep per modality is needed before concluding that descriptions inherently collapse earlier than video.
- **Synthetic scope and small probe set:** Two geometric clips, two artificial two-word phrases, two adapter/order seeds (`42`, `43`), three unrelated sampled prompts, and two general prompts establish clean causal mechanics but cannot estimate real-world Reel generalization, long-horizon forgetting, or rate of cognitive deterioration.
- **Audio models remain processor-only:** SmolVLM2 and Gemma 4 E2B passed metadata/processor wiring checks without loading weights; Gemma 3n returned HTTP 403 pending license acceptance.
- **Next experimental steps:** Repeat opposing mappings with new shapes/clips and phrase pairs; include a reversed-frame-order pair (identical frames, opposite motion) to separate motion from static appearance; add a continued-congruent control branch after send 16; broaden unrelated and general probes (including partial/lexical bleed metrics alongside raw replies); sweep learning rate per modality; and run an owned-clip audio discriminator (same transcript/frames, different laughter/tone/SFX) on Gemma 4 E2B.
