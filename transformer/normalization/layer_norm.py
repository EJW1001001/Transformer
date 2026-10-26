"""Layer normalization (Ba et al., 2016)."""

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """``weight * (x - mean) / sqrt(var + eps) + bias`` over the last dimension.

    Uses the biased variance, matching ``torch.nn.LayerNorm``.

    Args:
        d_model: Normalized dimension.
        eps: Numerical stability term.
        bias: Learn an additive bias.
    """

    def __init__(self, d_model: int, eps: float = 1e-5, bias: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(..., d_model)`` -> ``(..., d_model)``."""
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        out = self.weight * x_norm
        if self.bias is not None:
            out = out + self.bias
        return out
