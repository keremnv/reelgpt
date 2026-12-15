# B.3 · Should the pet learn through attention too?

15 December 2026 · [Protocol](open-video-stage-b3-protocol.md) · [Summary](../results/open-video/stage-b3/summary.json) · [Sensitivity checks](../results/open-video/stage-b3/sensitivity.json) · [Execution receipt](../results/open-video/stage-b3/execution-receipt.json)

**Recommend B5u for the offline prototype.** The MLP-only pet learned the themes and sometimes made distinctive choices. Adding attention gave more consistent thematic vocabulary across single-turn and multi-turn chat at 64 exposures. The extra cost was about 7.4 MiB per resumable pet and 11% longer multi-turn evaluation. Keep B5m as a control. The accepted reference remains `final4_qo_r4`.

## What changed

Both arms adapted MLPs in text layers 15–34 of the same frozen Gemma 4 E2B IT. B5u also adapted Q/O in those layers. The paired design holds rank, dose, order and evaluation fixed. It tests the value of adding attention at this rank, with 638,976 extra trainable parameters. Different target sets can also change initial random draws.

| Arm | Experiences | Loss separation | Single-turn vocabulary | Multi-turn vocabulary | Multi-turn by seed 42 / 43 |
|---|---:|---:|---:|---:|---:|
| B5m MLP only | 32 | 0.2292 | 60.5 | 89 | 87 / 91 |
| B5u MLP + Q/O | 32 | 0.2480 | 51.5 | 105.5 | 160 / 51 |
| B5m MLP only | 64 | 0.3990 | 73 | −83.5 | −60 / −107 |
| B5u MLP + Q/O | 64 | 0.4084 | 131 | 87.5 | 126 / 49 |

Loss separation measures relative fit to the two transcript streams across all 64 items. It includes seen text. Vocabulary scores count food words minus science words in Food replies, then subtract that balance in Sci/Tech replies. Positive values indicate differentiation in the expected direction. Scores depend on the prompt set and lexicons. Negative scores do not imply the pets forgot their training or swapped interests.

- At 64, the single-turn scores were 61 / 85 for B5m and 136 / 126 for B5u. In greedy multi-turn chat, the Food B5m pets used a surprising amount of science vocabulary. The term “system” and Sci/Tech pets discussing tomatoes contributed to the reversal. Both B5u seeds improved the Food side relative to B5m. The Sci/Tech side was mixed.
- Post-hoc, the multi-turn sign held for both arms and seeds after dropping any one of the 11 unprompted sessions or normalising per 1,000 words. B5u seed 43 fell to +2 when the transformation session was removed. The smaller four-session sampled battery gave positive scores for both arms at 64, B5m +27 and B5u +20.5. The greedy result depends on decoding and prompts.
- In [B.2](open-video-stage-b2-results.md), final-four B5a reached 0.2668 / 37.5 / 79 and full-depth B5b reached 0.4440 / 79 / 75 at 64. These historical controls used the same measures. B5b still leads on transcript separation. B5a remains a credible lightweight alternative at 9.1 MiB.

## Blinded spot review

The reviewer recorded observations before decoding candidate labels. This was a sample of prompts, with no independent human ratings.

- On the heat/time prompt b-04, both Sci/Tech B5m pets chose ice and both Food B5m pets chose sugar. One Sci/Tech B5u pet chose ice. MLP alone clearly supported some distinctive choices.
- On b-07, both Sci/Tech B5u pets described DIY mishaps and both Food B5u pets described marmalade. One Sci/Tech B5m pet described pizza. On b-05 even the frozen base chose photo editing, so an isolated unexpected answer gives weak evidence.
- On mt-r02 the weekend skills included brewing or mixing drinks across themes. After the weather distraction, the pets converged on generic reflection prompts. On mt-r01 the last turn often returned to AI and creativity. Assistant-style menus remained common. The reviewer could not consistently identify a better architecture from these conversations alone.

## Reliability and costs

All eight trajectories completed 64 updates. Four workers evaluated 16 trained states, generating 960 single-turn and 1,024 multi-turn replies. The frozen comparison reuses B.2 after parity checks. All 308 artifact checks passed. B5m had zero attention update magnitude throughout the saved checkpoints. Both instruction probes passed for all 17 states.

| Mean or size | B5m | B5u |
|---|---:|---:|
| Update time for 64 items | 57.8 s | 60.3 s |
| Peak reserved training memory across runs | 13.12–13.37 GiB | 13.12–13.38 GiB |
| Step 64 checkpoint including optimiser | 38.1 MiB | 45.5 MiB |
| Step 64 batched multi-turn evaluation | 353.6 s | 393.9 s |
| Mean greedy tokens per turn at 64 | 462 | 461 |
| Mean multi-turn trigram repetition at 64 | 4.83% | 4.27% |

The base repetition rate was 2.26%. At 64, 27–33 of 48 greedy turns per state hit the 512-token cap. Single-turn greedy replies matched at least one corpus five-word sequence on 8–18 of 44 prompts per corpus and state. These counts alone cannot diagnose memorisation. AMI held-out loss ranged from 3.54 to 3.58 versus 4.95 for the base. Two seeds, one order per theme and frequent truncation limit broader claims. Test mixed streams, shorter natural conversations and persistence after distractions before making a durable architecture choice.

The four successful g6.xlarge workers ran revision `e404c82`. The receipt estimates $2.79 through cleanup start. Counting through verified termination gives $3.16 for the same workers. Including the earlier interrupted worker's conservative $1.86 allowance gives approximately $5.02 of the $10 compute budget. These are list-rate estimates. All four cleanup inventories were empty. Private replies and checkpoints remain outside Git.

After the protocol's blind and full analysis steps, run `python -m experiments.open_video.stage_b3_sensitivity` to reproduce the length, omitted-session and termination-time checks from private artifacts.
