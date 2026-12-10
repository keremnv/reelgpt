"""Memory-bounded text-only causal loss for the pinned Gemma 4 PEFT path."""

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

IGNORE_INDEX = -100


def token_losses(hidden, labels, head, softcap, chunk_tokens=512):
    """Return per-position FP32 losses, with ignored targets contributing zero.

    Checkpoint the head and loss alone so autograd need only keep one block of
    vocabulary logits live. The transformer graph is shared across all chunks.
    """
    if hidden.ndim != 3 or labels.shape != hidden.shape[:2] or labels.shape[1] < 2 or chunk_tokens < 1:
        raise ValueError("Expected matching batched hidden states and causal labels")
    if any(p.requires_grad for p in head.parameters()):
        raise ValueError("This path requires a frozen vocabulary head")

    def block(states, targets):
        logits = head(states)
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        return F.cross_entropy(logits.float(), targets, reduction="none", ignore_index=IGNORE_INDEX)

    # Match the reference head geometry, including the final ignored row.
    states = hidden.reshape(-1, hidden.shape[-1])
    targets = F.pad(labels, (0, 1), value=IGNORE_INDEX)[:, 1:].reshape(-1)
    if torch.is_grad_enabled():
        chunks = [
            checkpoint(block, x, y, use_reentrant=False, preserve_rng_state=False)
            for x, y in zip(states.split(chunk_tokens), targets.split(chunk_tokens), strict=True)
        ]
    else:
        chunks = [block(x, y) for x, y in zip(states.split(chunk_tokens), targets.split(chunk_tokens), strict=True)]
    return torch.cat(chunks).reshape_as(labels)[:, :-1]


def gemma_causal_losses(model, input_ids, labels, attention_mask=None, *, chunk_tokens=512):
    """Use the same Gemma text transformer, followed by the chunked loss."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    config = base.config.get_text_config()
    if base.config.model_type != "gemma4" or not isinstance(base.lm_head, torch.nn.Linear):
        raise ValueError("Expected the pinned Gemma 4 conditional model and linear head")
    hidden = base.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False,
                        return_dict=True).last_hidden_state
    return token_losses(hidden, labels, base.lm_head, config.final_logit_softcapping, chunk_tokens)


def gemma_causal_loss(model, input_ids, labels, attention_mask=None, *, chunk_tokens=512):
    losses = gemma_causal_losses(model, input_ids, labels, attention_mask, chunk_tokens=chunk_tokens)
    return losses.sum() / labels[:, 1:].ne(IGNORE_INDEX).sum()
