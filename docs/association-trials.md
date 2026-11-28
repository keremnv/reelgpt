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

For the L4, build the experiment image on top of the verified Phase 0B CUDA image. The experiment image was built and imports were checked locally. Use the [direct EC2 Fleet and guest safeguards](phase0b.md#direct-g6-follow-up-in-the-alternate-account).

```bash
docker build --platform linux/amd64 -f experiments/associations/Dockerfile -t reelgpt:association-cuda .
mkdir -p runs/l4-associations
for frames in 2 4 8; do
  docker run --rm --gpus device=0 --network none -w /work \
    -e HF_HUB_OFFLINE=1 -e HF_HUB_CACHE=/cache \
    -e REELGPT_SOURCE_REVISION="$(git rev-parse HEAD)" \
    -v "$PWD:/work:ro" -v "$HF_HUB_CACHE:/cache:ro" -v "$PWD/runs/l4-associations:/results" \
    reelgpt:association-cuda python -m experiments.associations.run "/results/video-${frames}f" \
    --arm video --device cuda --dtype bfloat16 --media /work/runs/association-media \
    --video-probes --limit 1 --frames "$frames"
done
```

Run the same settings for every CUDA arm and use a CUDA unchanged-base report for send 0. CPU and CUDA runs differ in dtype in these commands. Keep them separate for behavioral comparisons. The runner records per-step peak CUDA allocated and reserved memory and synchronizes before recording step time. A one-step pilot includes cold allocator and first-step effects.

## Completed Qwen3-VL CPU arms

The initial CPU work completed the unchanged base, text-only and correctly paired video arms. Local training was stopped at the user's request to free memory. The reversed video arm reached send 16. The complete controlled matrix should compare branches on one backend and dtype.

The table reports changes from the unchanged base in mean phrase log probability per token. Positive association changes favor the original mapping. Negative changes favor its reverse. The reversed-video row is a checkpoint from the interrupted run.

| Training input | Fresh text at 1 / 4 / 16 / 20 sends | Held-out video at 1 / 4 / 16 / 20 sends |
| --- | --- | --- |
| Text alone | +0.008 / +0.045 / +0.470 / +0.473 | +0.003 / +0.010 / +0.036 / +0.077 |
| Paired video | +0.012 / +0.046 / +0.266 / +0.294 | +0.010 / +0.069 / +0.602 / +0.391 |
| Reversed video | +0.007 / −0.001 / −0.257 / — | −0.008 / −0.102 / −0.537 / — |

At send 16 the correctly paired and reversed video arms diverged by 0.523 log-probability units on fresh text and 1.139 on held-out video. Each arm saw the same caption stream. The two video branches' opposing shifts support event-specific learning with some text transfer on these probes. The text-only arm also moved the fresh-text score without seeing any association. The counterbalanced difference provides the cleaner test. Two fixed events, a single seed and closely related prompts leave generalization and practical value open.

Four conflicting sends reduced the paired branch's held-out video shift from +0.602 to +0.391. Its fresh-text score changed from +0.266 to +0.294 over the same four sends. That comparison mixes added dose with conflict. The experiment would need a continued-congruent branch to estimate the independent effect of conflict.

After 16 sends, neutral phrase log probabilities rose by 11.43 and 10.71 in the text-only arm and 11.85 and 10.44 in the paired-video arm. Neither phrase appeared verbatim in the three unrelated sampled replies at any completed checkpoint. [Unchanged base](../results/associations/qwen3vl-base-cpu.json) · [Text alone](../results/associations/qwen3vl-text-cpu.json) · [Paired video](../results/associations/qwen3vl-video-cpu.json) · [Interrupted reversed video](../results/associations/qwen3vl-video-reversed-partial-cpu.json)

## Example fresh-chat replies

For “Write two sentences about waiting for a train,” the unchanged Qwen3-VL reply was “Waiting for a train can feel like a quiet, patient moment, where time slows down and the world outside seems to pause. The anticipation builds”. At send 20 the text-only arm replied “cottonmouth”. At the same checkpoint the correctly paired video arm replied “Waiting for a train can feel like an endless patience, with the clock ticking by and the world outside slowly fading. The moment you finally board”. These are the saved replies under a 28-token cap and a matched sampling seed. The one-word response illustrates off-task drift on this probe. It contains neither trained phrase.

## Timing and scope

The Qwen3-VL branches trained 114,688 parameters per adapter. Uniform 2, 4, and 8 frame samples yielded 35, 70, and 140 visual tokens per clip. Each sample included the first and final decoded frames at 0 and 1.875 seconds. The native processor emitted video grids and pixels and the model retained its original vision path and DeepStack. The CUDA image loaded PyTorch 2.7.1+cu126, torchvision 0.22.1+cu126, Pillow 13.0.0 and CUDA 12.6 userland with networking disabled. [Processor frame sweep](../results/associations/qwen3vl-processor-sweep.json)

| Qwen3-VL CPU arm | Median update | Median post-update evaluation | Wall time | Peak host RSS |
| --- | ---: | ---: | ---: | ---: |
| Unchanged base | — | — | 55.7 s | 9.25 GiB |
| Text alone | 0.60 s | 42.9 s | 189.0 s | 9.45 GiB |
| Paired video | 6.17 s | 83.7 s | 522.6 s | 10.16 GiB |
| Reversed video through send 16 | 6.62 s | 79.5 s | — | — |

These FP32 runs shared the host and ran at different times. CPU timings include contention and cannot predict L4 performance. Host RSS is process memory. A planned 70-minute Virginia G6 lease costs about USD 0.95 at the listed EC2, disk and IPv4 rates, excluding transfer and taxes. [Public rate breakdown](aws.md#public-rates)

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

## Experiment choices still open

Repeat the opposing mappings with new shapes, different phrase pairs and multiple adapter and sampling seeds. Include a video pair with identical frames in opposite order to separate motion from appearance. Add a continued-congruent branch at send 16 and broaden the fresh-chat probes before drawing conclusions about persistence or spontaneous references. Use the same backbone, dtype and update schedule for all modality comparisons. Keep model size, modality and training objective open until the literal-description arms and the L4 benchmarks have been compared.
