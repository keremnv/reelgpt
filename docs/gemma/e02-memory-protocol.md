# E02 · Preregistered memory and numerical checks

10 December 2026 · [Frozen matrix](e02-representations.md) · [First L4 validation](e01-e02-completion.md) · [G1](../gemma-g0-g1.md)

The original 4,969-token update failed during the forward pass. At a width of 262,144, the complete BF16 head output is 2.43 GiB and its FP32 copy is 4.85 GiB. The prior C and D requested allocations match the FP32 copies to the precision reported by the allocator. The locked Transformers implementation applies Gemma's final soft cap before converting the logits to FP32 for cross-entropy. The dense eager attention path also forms eight-head score matrices with a quadratic sequence dimension and uses FP32 softmax. Four late attention modules carry LoRA gradients. The frozen foundation contributes roughly 9.5 GiB before activations. The 131,072 trainable FP32 parameters and two moment buffers contribute about 1.5 MiB combined before gradients. The reference allocator probe will record backbone, output head, loss and backward boundaries on the L4. [Previous allocator results](../../results/gemma/completion/shape-memory.json)

The candidate computes the original full-vocabulary projection and 30.0 soft cap in 128-position blocks. It uses PyTorch FP32 cross-entropy and recomputes each block during backward so the full probability and logit matrices do not remain live. Each visible target uses the original following-position label. The final input has no target and labels marked `-100` contribute zero. The denominator is the count of all unmasked next-token targets across the example, with no chunk-specific weighting. The transformer and eager attention remain unchanged. Fused linear cross-entropy in Liger and Apple's CCE are relevant alternatives. Their kernel paths and precision choices would require separate validation against the pinned model, so the first test uses the existing dependencies. [Liger kernel support](https://github.com/linkedin/Liger-Kernel) · [Apple CCE](https://github.com/apple/ml-cross-entropy)

## Gates fixed before testing

The reference and candidate see identical parameters, AdamW moments, tokens and masks for each short comparison. Continue from a reference update between cases to exercise both initially zero and nonzero LoRA factors and persistent moments. Include 41, 257 and 513 positions on the real L4 model, with an interior masked region and a right-padded case. Compare the reference model's scalar and FP32 individual target losses, each trainable tensor's gradients and gradient norm, and the adapter after a real AdamW update. Nonfinite results fail.

| Quantity | Maximum difference |
| --- | ---: |
| Mean loss, absolute | 0.008 nats per target |
| Any per-target loss, absolute | 0.04 nats |
| Per-tensor gradient relative L2 | 2.5% |
| Per-tensor max absolute gradient error relative to the reference tensor's peak absolute gradient | 2.5% |
| Per-tensor gradient norm relative error | 2% |
| Per-tensor update relative L2, using the change from the initial adapter as reference | 2% |
| Adapter weight maximum absolute error after the update | 0.00015 |

Exact zero references require exact zero for relative checks. These bounds allow BF16 tiling and FP32 reduction order differences and require agreement in both the direction and magnitude of learning. The AdamW criteria also bound updates in near-zero gradient coordinates. Record the observed error for every tensor and case. Full-length execution requires every comparison to pass.

The long tests use the actual E02 formatter on original diagnostic observations and adjust synthetic caption length to hit the frozen token lengths. Use one example, no truncation or sequence padding, BF16 foundation, FP32 LoRA, persistent AdamW and the same settings in every arm. A completed forward, backward and AdamW step with the foundation unchanged is the physical-fit criterion. Report the prior 18 GiB headroom threshold separately. A deterministic fresh-process recovery compares uninterrupted G1 fixtures against a save at step three and a fresh resume, requiring exact losses, hashes, optimiser counters and both moment tensors. Existing checkpoint compatibility checks include mismatched run or loss contracts and bad or missing files.

If the loss-only run fails, evaluate model activation checkpointing independently before combining changes. No real corpus data or training is authorised by this protocol. The initial lock is preserved byte for byte. [Initial machine-readable lock](../../results/gemma/e02-memory/l4-v1/protocol.json)
