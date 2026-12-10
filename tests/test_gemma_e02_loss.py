import pytest
import torch
from torch.nn import functional as F

from experiments.gemma.e02.resolve_permissions import OUTPUT, resolve
from experiments.gemma.validate import read_json
from reelgpt.gemma_loss import token_losses


@pytest.mark.parametrize("chunk_tokens", [1, 3, 256])
def test_full_vocabulary_chunks_preserve_causal_masking_padding_and_hidden_gradients(chunk_tokens):
    rng = torch.Generator().manual_seed(42)
    head = torch.nn.Linear(8, 16, bias=False).requires_grad_(False)
    first = torch.randn((2, 7, 8), generator=rng, requires_grad=True)
    second = first.detach().clone().requires_grad_(True)
    labels = torch.tensor([[-100, 3, 2, -100, 9, 1, -100],
                           [-100, -100, 12, 5, 1, -100, -100]])
    reference = torch.tanh(head(first) / 30.0) * 30.0
    expected = F.cross_entropy(reference[:, :-1].float().transpose(1, 2), labels[:, 1:], reduction="none")
    actual = token_losses(second, labels, head, 30.0, chunk_tokens)
    valid = labels[:, 1:].ne(-100)
    (expected.sum() / valid.sum()).backward()
    (actual.sum() / valid.sum()).backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(second.grad, first.grad)
    assert (actual[~valid] == 0).all()
    assert (second.grad[:, -1] == 0).all()
    assert head.weight.grad is None


def test_chunked_loss_rejects_unsafe_head_or_shapes():
    head = torch.nn.Linear(4, 5)
    states = torch.ones((1, 3, 4))
    labels = torch.ones((1, 3), dtype=torch.long)
    with pytest.raises(ValueError, match="frozen vocabulary"):
        token_losses(states, labels, head, 30)
    with pytest.raises(ValueError, match="matching batched"):
        token_losses(states, labels[:, :2], head.requires_grad_(False), 30)


def test_permission_resolution_keeps_all_frozen_item_classifications():
    report = resolve()
    assert report == read_json(OUTPUT)
    assert len(report["records"]) == 63 and not report["data_ready"]
    assert sum(bool(r["exclusion_reason"]) for r in report["records"]) == 55
    assert sum(r["resolution_route"] == "scoped_review" for r in report["records"]) == 8
