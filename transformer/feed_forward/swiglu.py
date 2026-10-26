"""SwiGLU gated feed-forward network (Shazeer, 2020)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """``w_down(silu(w_gate(x)) * w_up(x))``, as used in LLaMA/PaLM.

    Note that ``d_ff`` is used as-is: SwiGLU has three matrices, so for a parameter count
    comparable to :class:`FeedForward` choose ``d_ff`` about 2/3 as large.

    Args:
        d_model: Input/output width.
        d_ff: Hidden width.
        dropout: Dropout on the gated hidden activations.
        bias: Bias in the linear layers.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0, bias: bool = False):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=bias)
        self.w_up = nn.Linear(d_model, d_ff, bias=bias)
        self.w_down = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(batch, seq, d_model)`` -> ``(batch, seq, d_model)``."""
        gated = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.w_down(self.dropout(gated))
