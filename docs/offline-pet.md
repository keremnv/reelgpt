# Raise a local pet

The [B5u decision](decisions/0004-offline-b5u.md) sets the learner for this prototype. Use your own synthetic or rights-cleared material. The pet can learn personal details, repeat them or lose useful behaviour. This single-machine research build has no independent safety filter.

## Setup

Use Linux, uv and Python 3.11. FFmpeg and ffprobe are required for video. From the checkout root, run these once for a CPU installation.

```bash
uv sync --project experiments/gemma --locked --extra cpu
bash infra/gemma/cache-local.sh
```

For a CUDA installation use the same sync command with `--extra cuda` instead. The cache script downloads about 10.3 GB to `.local/pet-model` and checks each file against the pinned SHA-256 list. The launcher sets offline mode. Each new model process rechecks the files before loading. CPU runs can be slow and memory intensive. The CPU path keeps the BF16 forward pass and accumulates input gradients for frozen linear layers in FP32 blocks. CUDA uses the original B.3 backward path. Do not expect bit-for-bit equality across devices. The interactive chat command keeps one model loaded.

## First session

```bash
./pet Pip create
./pet Pip feed --text 'The little green boat drifts past the reeds.' --key boat-1
./pet Pip status
./pet Pip learn
./pet Pip chat --version 1
```

Ask a few questions. Use `/reset` for a fresh conversation or `/quit` to exit. To compare with the original base, ask both versions the same question.

```bash
./pet Pip chat --version 0 --message 'Where would you go for a walk?'
./pet Pip chat --version 1 --message 'Where would you go for a walk?'
./pet Pip promote 1
./pet Pip chat
```

Promotion is your manual review decision. Check for repetition, incoherence, inappropriate replies or disclosure before promoting. A single exposure might make no visible difference. Chat does not feed the learner. It retains up to six prior turns in memory, with a 4,096-token conversation budget including the reply. Use `--limit 64` for shorter replies. A normal chat resolves the active version each turn. A preview stays on the requested version.

## Upload videos in a browser

Run `./upload --open` from the checkout. The [media inbox](http://127.0.0.1:8765/) runs on this computer. Use Ctrl+C in its terminal to stop it. For a different port use `./upload --port 8767 --open`.

1. Create or select a pet. Drop a batch of videos, use **Choose videos**, or paste copied video files if the browser exposes them. A copied Instagram link is just a URL and cannot be pasted as a video.
2. Preview clips and optionally add captions. Turn speech and on-screen text extraction on or off for this batch. The inbox also reads embedded subtitles.
3. Click **Feed**. Each video is processed locally in list order. Expand a recent feed to inspect the exact training text. The original video is temporary. The receipt, media hash, observations and text persist. Clips without usable text are recorded and skipped.
4. Use the displayed `./pet NAME learn` command in a second terminal to consume **all pending submissions** for that pet. The inbox does not start Gemma or approve new versions. Refocus the page to refresh counts.

Use trusted, rights-cleared MP4, MOV or WebM videos up to five minutes, 4K and 250 MiB each. The inbox is local and single-user. Never expose it as a public endpoint. It has access to every pet under its root. A retry of the same in-page request carries a delivery key. Selecting the same file again counts as a new experience.

The inbox uses the root Python environment for extraction and shares the pet store with the Gemma CLI. The local checkout already has the extractors. For a fresh checkout, install FFmpeg and run the following setup once with network access. Reinclude the media extra if resyncing the environment for other tasks.

```bash
uv sync --locked --extra cpu --extra media
.venv/bin/hf download openai/whisper-small --revision 973afd24965f72e36ca33b3055d56a652f456b4d --include '*.json' 'merges.txt' 'model.safetensors'
./upload --open
```

The inbox uses Whisper Small and RapidOCR locally with network model lookups disabled. Speech and OCR can be inaccurate. A silent clip with no readable text needs a caption. See [Instagram feasibility](instagram.md) for the separate DM test.

## Feed media from the terminal

```bash
./pet Pip feed --file my-transcript.txt
./pet Pip feed --video my-clip.mp4 --caption 'A slow morning on the river.'
./pet Pip feed --video another.mp4 --subtitles another.vtt
./pet Pip learn
./pet Pip chat --version 2
./pet Pip promote 2
./pet Pip restore 1
./pet Pip restore 2
```

Video ingestion automatically checks embedded subtitles. External SRT or WebVTT takes priority. The learner receives the combined text from the existing extraction pipeline. It never trains directly on frames or sound. Optional `--asr` requires locally cached Whisper weights and `--ocr` requires RapidOCR in the Gemma environment. Neither runs by default. With no usable text, the submission is marked textless and skipped. The source video stays in place. Keep the original yourself.

## State and recovery

- Names use letters, digits, hyphens and underscores. Each pet has its own private directory in `.local/pets`. Use `./pet --root SOME_DIRECTORY Pip status` to choose another store. Treat that directory as sensitive. Store only trusted local checkpoints.
- Each feed creates a new receipt. Reuse a `--key` to retry the same submission without duplication. Deliberately submitting an item twice with distinct keys creates two experiences.
- Learning seals all pending items in receipt order. The input is the raw text with BOS and EOS boundaries, using up to 2,046 content tokens per exposure. Longer inputs split in order with source IDs and token offsets. Timing information stays with the parent observations. Segment-level timestamps are not inferred.
- One writer per pet. A completed exposure commits its adapter, optimiser, RNG and cursor before the next update. Rerun `learn` after interruption. It uses the same sealed bundle and resumes from the last committed step. New arrivals after an interruption wait for the next bundle. An uncommitted step can be recomputed. A crash can leave unreferenced files.
- Each completed bundle retains a candidate checkpoint of roughly 45.5 MiB. Version 0 always serves the untrained foundation. Restore changes the serving pointer and keeps exposure history. To continue training, promote the pending candidate or restore the newest approved version. A held candidate blocks further learning on this lineage. There is no automatic deletion or rejection flow.
- Back up the whole pet directory while idle. The JSON index controls which files are live. Checksum failures stop loading. Avoid editing the index or moving individual files between pets.

## Local validation · 15 December 2026

On the CPU checkout, one smoke pet learned two short synthetic sentences across separate processes, with a promotion between them. Another learned both in order in one bundle. Their final adapter tensors and AdamW state tensors had zero maximum absolute difference across all 200 trainable tensors. The restarted pet answered a two-turn conversation, then switched from v2 to v1 and back while retaining its two exposures. This verifies the short recovery path. It does not establish long-term retention or behavioural change.

A generated video with a caption queued one experience. The same video without a caption or other text stayed textless. A separate browser test extracted speech and on-screen text from a generated video and a caption from a second clip. The CUDA CLI path is untested here.
