"""Isolate the output head on CPU at full Gemma vocabulary width."""

import argparse
from pathlib import Path
import resource
import time

import torch
from torch.nn import functional as F

from experiments.gemma.e02.prepare_memory import PROTOCOL
from experiments.gemma.validate import read_json
from reelgpt.gemma_loss import token_losses
from reelgpt.run import write_json


def profile(mode, output):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    vocab = 262144
    hidden = torch.randn(1, 513, 32, dtype=torch.bfloat16, requires_grad=True)
    head = torch.nn.Linear(32, vocab, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    labels = torch.randint(0, vocab, hidden.shape[:2])
    labels[:, 0] = -100
    count = labels[:, 1:].ne(-100).sum()
    tensor_sizes = {}

    def pack(tensor):
        if tensor.ndim >= 2 and tensor.shape[-1] == vocab:
            storage = tensor.untyped_storage()
            tensor_sizes[storage.data_ptr()] = {"dtype": str(tensor.dtype), "shape": list(tensor.shape),
                                                "bytes": storage.nbytes()}
        return tensor

    initial_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    start = time.perf_counter()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        if mode == "reference":
            logits = torch.tanh(head(hidden) / 30.0) * 30.0
            shift = F.pad(labels, (0, 1), value=-100)[:, 1:]
            loss = F.cross_entropy(logits.float().reshape(-1, vocab), shift.reshape(-1))
        else:
            spec = read_json(PROTOCOL)
            loss = token_losses(hidden, labels, head, 30.0, spec["chunk_tokens"]).sum() / count
    saved = list(tensor_sizes.values())
    loss.backward()
    write_json(output, {"mode": mode, "sequence_length": 513, "vocabulary": vocab, "hidden_width": 32,
                        "torch": str(torch.__version__), "loss": loss.item(), "forward_saved_vocab_tensors": saved,
                        "host_initial_peak_rss_bytes": initial_rss,
                        "host_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                        "process_update_s": time.perf_counter() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reference", "chunked"))
    parser.add_argument("output", type=Path)
    profile(**vars(parser.parse_args()))
