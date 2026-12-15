# 0004 · B5u for the offline pet

Accepted for the offline prototype on 15 December 2026. [B.3 comparison](../open-video-stage-b3-results.md) · [Local guide](../offline-pet.md)

Kerem selected B5u after the paired study. Each pet starts from the same pinned Gemma 4 E2B IT foundation. Its independent adapter targets Q/O and MLP gate, up and down projections in text layers 15–34. Standard LoRA uses rank 4, alpha 8, zero dropout and seed 42. AdamW retains moments across versions at learning rate 0.0003 and zero weight decay. Only the 3,956,736 adapter parameters learn.

This updates the adapter choice in [0003](0003-open-ended-learning.md) for the offline prototype. Keep the final-four reference for historical comparisons. B5u showed more consistent vocabulary separation than MLP-only in the primary greedy battery at 64 exposures, with mixed results under sampling. Persistent character remains an open question.

A local owner explicitly promotes a candidate after reviewing it. Serving can return to any approved version or the original base. Before learning again the owner must restore the latest approved version. Branching and replay are outside this prototype.
