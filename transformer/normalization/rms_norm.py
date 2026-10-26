"""Root-mean-square normalization (Zhang & Sennrich, 2019)."""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """``weight * x / sqrt(mean(x^2) + eps)``: LayerNorm without centering or bias.

    Args:
        d_model: Normalized dimension.
        eps: Numerical stability term.
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(..., d_model)`` -> ``(..., d_model)``."""
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * (x / rms)
