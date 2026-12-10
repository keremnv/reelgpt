"""Compare causal loss, trainable gradients and complete AdamW updates."""

from copy import deepcopy

import torch
from torch.nn import functional as F

from reelgpt.gemma_loss import gemma_causal_losses


def relative(error, scale):
    return error / scale if scale else (0.0 if error == 0 else float("inf"))


def compare(model, optimizer, inputs, chunk_tokens, tolerances):
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    initial = {name: p.detach().clone() for name, p in params.items()}
    initial_state = deepcopy(optimizer.state_dict())

    def restore(weights, state):
        with torch.no_grad():
            for name, p in params.items():
                p.copy_(weights[name])
        optimizer.load_state_dict(deepcopy(state))

    def measure(loss, tokens):
        loss.backward()
        grads = {name: p.grad.detach().clone() for name, p in params.items()}
        optimizer.step()
        return {
            "loss": loss.item(), "token_losses": tokens.detach(), "grads": grads,
            "weights": {name: p.detach().clone() for name, p in params.items()},
        }

    labels = inputs["labels"][:, 1:]
    optimizer.zero_grad(set_to_none=True)
    output = model(**inputs, use_cache=False)
    with torch.no_grad():
        reference_tokens = F.cross_entropy(output.logits[:, :-1].float().transpose(1, 2), labels, reduction="none")
    reference = measure(output.loss, reference_tokens)
    reference_state = deepcopy(optimizer.state_dict())
    del output
    restore(initial, initial_state)

    optimizer.zero_grad(set_to_none=True)
    tokens = gemma_causal_losses(model, **inputs, chunk_tokens=chunk_tokens)
    actual = measure(tokens.sum() / labels.ne(-100).sum(), tokens)

    metrics = {
        "mean_loss_abs": abs(actual["loss"] - reference["loss"]),
        "token_loss_max_abs": float((actual["token_losses"] - reference["token_losses"]).abs().max()),
    }
    tensors = {}
    for name, expected in reference["grads"].items():
        got = actual["grads"][name]
        error = got - expected
        ref_norm = float(expected.norm())
        expected_weights = reference["weights"][name]
        update_error = actual["weights"][name] - expected_weights
        tensors[name] = {
            "gradient_rel_l2": relative(float(error.norm()), ref_norm),
            "gradient_rel_peak": relative(float(error.abs().max()), float(expected.abs().max())),
            "gradient_norm_rel": relative(abs(float(got.norm()) - ref_norm), ref_norm),
            "update_rel_l2": relative(float(update_error.norm()), float((expected_weights - initial[name]).norm())),
            "adapter_max_abs": float(update_error.abs().max()),
        }
    restore(reference["weights"], reference_state)
    optimizer.zero_grad(set_to_none=True)
    return {
        "reference_loss": reference["loss"], "chunked_loss": actual["loss"],
        "supervised_tokens": int(labels.ne(-100).sum()), **metrics, "trainable_tensors": tensors,
        "passed": (all(value <= tolerances[key] for key, value in metrics.items())
                   and all(value <= tolerances[key] for tensor in tensors.values() for key, value in tensor.items())),
    }
