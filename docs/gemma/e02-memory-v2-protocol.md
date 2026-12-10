# E02 · Second fixed-block loss candidate

10 December 2026 · [Initial preregistration](e02-memory-protocol.md) · [First CUDA equivalence result](../../results/gemma/e02-memory/l4-v1/equivalence.json)

The 128-position candidate failed the original AdamW tolerance for the 257-position masked test on the actual L4 model. The greatest per-tensor gradient relative L2 error for that case was 0.69%, yet the greatest relative update difference was 5.70% and the largest difference in an adapter weight was 0.00037675. The gate stopped before full-length updates. The tolerances remain fixed.

This second candidate uses uniform 512-position blocks and retains the reference's final ignored logit row in the head projection. Retaining that row preserves the GEMM dimensions for short inputs. Larger blocks change the head's CUDA GEMM tiling while still avoiding the full-width sequence allocation. Test the same three comparison inputs and add a 769-position interior-mask case so the gradient and update gates cover a genuine split with supervised tokens in both blocks. The 769-position input also exercises a partial final block. Use the same original fixture-building rules and persistent optimiser state. A passing short test is required before attempting the four full shapes on the same worker. The objective, Gemma soft cap, eager attention, LoRA, AdamW, precision and numeric tolerances are unchanged.

[Second machine-readable lock](../../experiments/gemma/e02/memory-protocol.json)
