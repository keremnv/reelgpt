# ReelGPT

ReelGPT is a personalised, evolving AI pet and game. Users feed it media, chat with it, and observe how its character develops over time through accumulated experiences.

Every pet begins from the same frozen Gemma 4 E2B IT foundation model and develops independently through its owner's submissions and learning history. We do not prescribe a personality, teach a curriculum, or optimise towards a target conversational style. The intended experience is reactive, intuitive, playful, developmental, and personalised — capable of developing unexpected interests, associations, vocabulary, humour, and quirks without either the user or the developer knowing in advance what the pet will become. Brainrot is a possible entertaining outcome, not an objective; we do not deliberately optimise for incoherence, repetition, or silliness.

ReelGPT is a digital pet, not an educational assistant, knowledge assistant, or research interface. Our text-first, interface-independent research track exists to understand the learning mechanism needed to build this product, not to redefine it as a conventional fine-tuning benchmark. Instagram DMs are the intended first external interface, subject to media access and platform approval.

[Research path and results](docs/research-path.md) · [Public release procedure](release/README.md)

## Upload videos

Run `./upload --open` to open the [local media inbox](http://127.0.0.1:8765/). Create or choose a pet, drop in videos and review their extracted speech, subtitles and screen text. The inbox queues experiences for the same pet CLI below. [First-time media setup](docs/offline-pet.md#upload-videos-in-a-browser) · [Instagram DM feasibility](docs/instagram.md)

## Try the offline pet

The [local prototype](docs/offline-pet.md) uses the [B5u learner](docs/decisions/0004-offline-b5u.md) selected after [B.3](docs/open-video-stage-b3-results.md). Each pet has its own adapter, optimiser and chronological feed. Chat stays in memory. The earlier final-four adapter remains a research reference.

On Linux, prepare the CPU environment and download the pinned model once. Skip the first two commands if already set up.

```bash
uv sync --project experiments/gemma --locked --extra cpu
bash infra/gemma/cache-local.sh
./pet Pip create
./pet Pip feed --text 'The green boat drifts past the reeds.'
./pet Pip learn
./pet Pip chat --version 1
```

Use `/quit` to leave the preview. If the candidate looks good, run `./pet Pip promote 1` and then `./pet Pip chat`. The [guide](docs/offline-pet.md) covers video, rollback, recovery and limits. See the [handover](HANDOVER.md) for research status.

The [experiment index](docs/experiments.md#research-index) links earlier work. Local smoke tests below exercise infrastructure. Gemma GPU experiments use the separate lock in `experiments/gemma/`.

## Local setup

Use Linux x86-64 and uv 0.12.5. The Python version and dependency lock are checked in.

```bash
uv sync --locked --extra cpu
uv run --locked --extra cpu python -m pytest -q
uv run --locked --extra cpu cfn-lint -r eu-west-2 us-east-1 -t infra/storage.yml infra/worker.yml
for script in infra/*.sh; do bash -n "$script"; done

REELGPT_SOURCE_REVISION=$(git rev-parse HEAD) \
  uv run --locked --extra cpu python -m reelgpt.run \
  --id smoke-001 --config fixtures/smoke.json \
  --input fixtures/tokens.json --input fixtures/probes.json \
  -- python -m reelgpt.smoke
```

Run IDs are single-use. Choose a fresh ID for each attempt. The CPU fixture uses an untrained model with a synthetic token vocabulary and measures the mechanics of updating and replaying predictions. See the [artifact conventions](docs/experiments.md) and [AWS runbook](docs/aws.md).

## Historical Qwen experiments

The [v0.1 text baseline](docs/decisions/0002-v0.1-text-baseline.md) uses Qwen2.5-0.5B-Instruct. The commands below reproduce historical runs.

### Try the v0.1 text baseline

```bash
uv run --locked --extra cpu python -m reelgpt.chat "What could I see on a rainy walk?"
```

The first reply downloads the pinned model and tokenizer from Hugging Face. Later runs can use the local cache with `HF_HUB_OFFLINE=1`. Each invocation starts a fresh chat and prints a single greedy reply using the baseline system message. The Phase 0 synthetic fixture above remains available for testing adapter mechanics.

To compare checkpoints, put held-out messages in a JSON array such as `["Name a shape with three sides."]` in `runs/probes.json`. Use the same file for both runs.

```bash
HF_HUB_OFFLINE=1 uv run --locked --extra cpu python -m reelgpt.chat \
  --probes runs/probes.json > runs/base-replies.json
HF_HUB_OFFLINE=1 uv run --locked --extra cpu python -m reelgpt.chat \
  --probes runs/probes.json --adapter runs/my-run/adapter > runs/adapter-replies.json
```

Each report records the pinned base revision, system message, decoding settings, and any adapter file hashes. Supply a local PEFT adapter saved for the pinned Qwen checkpoint with safetensors weights.

### Phase 0B workloads

The [operational runbook](docs/phase0b.md) covers model caching, Qwen LoRA branching, context distillation, generated video and audio, and the isolated Qwen3-VL benchmark. The [AWS runbook](docs/aws.md) covers deployment and guarded smoke runs.

### First learning trials

The [association experiment](docs/association-trials.md) compares an unchanged base, text-only exposure, correctly paired and reversed video, and literal scene descriptions. Reproduce the generated clips and adapter updates with the pinned environments. The [run reports](results/associations/) preserve the fresh-chat replies and per-exposure measurements.

### Overnight text-first longitudinal study

The [longitudinal study](docs/longitudinal-study.md) runs a reusable offline ingestion pipeline ([reelgpt/ingest.py](reelgpt/ingest.py): FFmpeg, multilingual `openai/whisper-small`, and RapidOCR with deduplication and explicit `textless` tracking) on 107 rights-cleared Wikimedia Commons short videos alongside a separately labelled Apache-2.0 text-only corpus and a separate controlled association diagnostic. All 61 L4 GPU reports and manifests are archived under [results/longitudinal/](results/longitudinal/) and [corpora/](corpora/).

## Data handling

Keep model files, raw media, DM payloads, account identifiers and credentials outside Git. Use synthetic or otherwise rights-cleared data for research. Project access is private. Upstream packages and checkpoints retain their own terms.