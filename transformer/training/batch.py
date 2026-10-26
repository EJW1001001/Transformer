"""Batch dispatch shared by the trainer and evaluator."""

from typing import Sequence, Tuple

import torch
import torch.nn as nn


def forward_batch(
    model: nn.Module, batch: Sequence[torch.Tensor], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run the model on a batch and return (logits, targets).

    Decoder-only batches are (input_ids, targets); encoder-decoder batches are (src_ids, tgt_in, tgt_out).
    All tensors are ``(batch, seq)`` int ids; logits are ``(batch, seq_tgt, vocab_size)``.

    Raises:
        ValueError: If the batch does not have 2 or 3 tensors.
    """
    batch = [t.to(device) for t in batch]
    if len(batch) == 2:
        inputs, targets = batch
        return model(inputs), targets
    if len(batch) == 3:
        src, tgt_in, tgt_out = batch
        return model(src, tgt_in), tgt_out
    raise ValueError(f"Expected a batch of 2 or 3 tensors, got {len(batch)}")
