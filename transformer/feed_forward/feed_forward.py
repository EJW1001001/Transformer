"""Classic two-layer MLP."""

import torch
import torch.nn as nn


class FeedForward(nn.Module):
    """``linear2(dropout(act(linear1(x))))`` with GELU or ReLU.

    Args:
        d_model: Input/output width.
        d_ff: Hidden width.
        dropout: Dropout on the hidden activations.
        activation: ``"gelu"``; any other value selects ReLU.
        bias: Bias in both linear layers.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0, activation: str = "gelu", bias: bool = True):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff, bias=bias)
        self.linear2 = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU() if activation == "gelu" else nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(batch, seq, d_model)`` -> ``(batch, seq, d_model)``."""
        return self.linear2(self.dropout(self.activation(self.linear1(x))))
