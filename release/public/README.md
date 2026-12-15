# ReelGPT

What would a pet talk about after a month of cooking videos? Would a second pet raised on science clips pick different examples? ReelGPT is a local prototype for studying how an AI pet changes as you feed it media.

**Try it** · [First session](docs/offline-pet.md) · [Video inbox](docs/offline-pet.md#upload-videos-in-a-browser) · [Research path](docs/research-path.md) · [B.3 results](docs/open-video-stage-b3-results.md)

Each pet starts with the same frozen Gemma 4 E2B IT model. A small, separate set of weights learns from each pet’s feed in order. You can chat with a candidate before you promote it and restore an earlier version. Chat history stays in memory and never enters the training queue.

```mermaid
flowchart LR
    V[Local video] --> E[Subtitles, speech, OCR and captions]
    E --> Q[Ordered text feed]
    T[Text] --> Q
    Q --> L[Update pet adapter]
    L --> P[Preview in chat]
    P --> A[Promote or keep current version]
```

## Raise a pet

Use Linux x86-64, Python 3.11 and uv. The first setup downloads about 10.3 GB of weights. CPU learning needs substantial RAM and can be slow. Start with a short invented sentence.

```bash
uv sync --project experiments/gemma --locked --extra cpu
bash infra/gemma/cache-local.sh
./pet Pip create
./pet Pip feed --text 'The green boat drifts past the reeds.' --key boat-1
./pet Pip learn
./pet Pip chat --version 1
```

Try asking “Where would you take me for a walk?” Type `/quit` and try the same question with `./pet Pip chat --version 0`. One sentence may make no visible difference. If you like the candidate, run `./pet Pip promote 1`. See [state and recovery](docs/offline-pet.md#state-and-recovery) before switching versions.

## Feed a video

Install FFmpeg and ffprobe, then follow the [one-time media setup](docs/offline-pet.md#upload-videos-in-a-browser). Run `./upload --open`, choose Pip and drop in a video you own. Add a caption to a silent clip. Click **Feed** and inspect the extracted text before running `./pet Pip learn`. Frames and audio never enter the learner directly.

Keep the inbox local. The pet can repeat personal information and produce inappropriate replies. Only use material you have permission to process. The [Instagram webhook experiment](docs/instagram.md) is isolated from the pet. Live Reel delivery and access to playable video remain unverified.

## What changed in the experiments?

The [earlier Qwen studies](docs/research-summary.md) explored recall and transfer. The [Gemma studies](docs/research-path.md) asked whether training on different topics changes what a pet says. In the latest comparison, adapting the upper MLPs alone improved prediction of the corresponding transcripts. Adding attention adapters helped thematic vocabulary in greedy conversations at 64 exposures.

| Upper 20 layers | Trainable parameters | Greedy multi-turn score | Sampled multi-turn score |
|---|---:|---:|---:|
| MLP only (B5m) | 3,317,760 | −83.5 | +27 |
| MLP and attention Q/O (B5u) | 3,956,736 | +87.5 | +20.5 |

A positive score means more food words relative to science words in the cooking group compared with the science group. The sampled battery had fewer sessions. Scores depend on prompts, decoding and word lists. [B5u](docs/decisions/0004-offline-b5u.md) is a provisional choice. We still need to test whether conversational habits persist across mixed interests, different orders and longer feeds.

## Reproducing

```bash
uv sync --locked --extra cpu
uv run --locked --extra cpu python -m pytest -q
```

The suite checks the local pet, media ingestion, webhook handling and published B.3 metrics without downloading the foundation. The [B.3 protocol](docs/open-video-stage-b3-protocol.md) explains which inputs remain private. For earlier experiments see [reproduction instructions](docs/reproducing.md), [run conventions](docs/experiments.md) and the [original research overview](https://github.com/keremnv/reelgpt-research/blob/9c73967bf734292941840c537431636518dc540d/README.md).

To chat with the earlier Qwen baseline, run `uv run --locked --extra cpu python -m reelgpt.chat "What could I see on a rainy walk?"`. This separate experiment downloads its own model. The Gemma [validation protocol](experiments/gemma/protocol.json) describes the earlier final-four reference. The pet uses the [B5u adapter definition](experiments/open_video/stage_b3.py).

Original code and documentation use the [MIT licence](LICENSE). See [data and redistribution](DATA.md) and [third-party components](THIRD_PARTY.md) for the scope of the release.
