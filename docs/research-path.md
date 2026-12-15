# From video exposure to a local pet

The question is whether two pets that start with identical weights can develop different conversational habits through experience. A pet only sees text extracted from its feed. A change in how well it predicts that text is the first test. Whether it makes different choices in ordinary conversation is a separate question.

## Five milestones

| Step | Question | Evidence and decision |
|---|---|---|
| 1. Establish a baseline | Does sequential training leave a measurable trace? | [Qwen studies](phase2-results.md) measured recall, transfer and drift. Repetition can lead to memorisation. |
| 2. Separate topic from general adaptation | Does the kind of media matter? | Gemma stages A, A.1 and A.2 compared representations, a matched text control and concentrated themes. Both video and control text changed behaviour at 70 exposures. At 32 exposures the Food and Sci/Tech streams separated more clearly on transcript loss than a mixed stream. |
| 3. Choose what learns | Does the pet benefit from adapting attention? | B.1 screened nine configurations. B.2 compared four across two themes. [B.3](open-video-stage-b3-results.md) paired upper-layer MLPs alone with the same MLPs plus attention. |
| 4. Build the prototype | Can an owner feed, inspect and restore a pet? | The [local pet](offline-pet.md) uses [B5u](decisions/0004-offline-b5u.md). The upload inbox queues experiences. [Instagram](instagram.md) is a separate receive-only test. |
| 5. Test persistence | Do interests survive distractions and changes of topic? | Planned. Compare mixed feeds and different orders over 128–256 experiences. Blind the reviewers and track coherence, repetition and spontaneous associations. |

## What B.2 established

At 64 exposures, adding final-four MLP adapters to attention (B5a) gave a transcript loss separation of 0.2668 and a multi-turn vocabulary score of +79. The parameter-matched attention control (B0r24) scored 0.2142 and −4.5. The full-depth B5b reached 0.4440 and +75. On two fresh Sci/Tech runs B5b took about 69 seconds for updates, versus 21 seconds for B5a. These are training measurements on the study hardware.

## Why B.3 changed the prototype

Both upper-layer configurations learned the two themes. At 64 exposures, MLP-only B5m scored −83.5 on the primary greedy multi-turn vocabulary measure. Adding query and output projections (B5u) raised that score to +87.5. The smaller sampled battery favoured B5m slightly. B5u also has more trainable parameters. Two seeds and a single order per theme leave open whether attention adaptation is necessary. The choice is provisional.

Read the [paired protocol](open-video-stage-b3-protocol.md) and [results](open-video-stage-b3-results.md) for definitions, per-seed results and counterexamples.
