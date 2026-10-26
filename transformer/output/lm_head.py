"""Language-model head."""

from typing import Optional

import torch
import torch.nn as nn


class LMHead(nn.Module):
    """Linear projection from hidden states to vocabulary logits.

    Args:
        d_model: Hidden width.
        vocab_size: Number of output classes.
        tied_embedding: If given, the projection weight *is* this embedding's weight
            (weight tying), so the two are updated together.
        bias: Learn an output bias.
    """

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        tied_embedding: Optional[nn.Embedding] = None,
        bias: bool = False,
    ):
        super().__init__()
        self.linear = nn.Linear(d_model, vocab_size, bias=bias)
        if tied_embedding is not None:
            self.linear.weight = tied_embedding.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(batch, seq, d_model)`` -> ``(batch, seq, vocab_size)`` logits."""
        return self.linear(x)
