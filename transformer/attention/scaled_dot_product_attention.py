"""Scaled dot-product attention, ``softmax(Q K^T / sqrt(d_k)) V``."""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):
    """Core attention kernel (no projections, no heads bookkeeping).

    Implemented explicitly (rather than with ``F.scaled_dot_product_attention``) so the
    attention weights can be returned and inspected. Numerically matches the PyTorch
    reference op; see ``tests/test_math_correctness.py``.

    Args:
        dropout: Dropout probability applied to the attention weights.
    """

    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Attend from ``query`` to ``key``/``value``.

        Args:
            query: ``(batch, n_heads, seq_q, head_dim)``.
            key: ``(batch, n_heads, seq_k, head_dim)``.
            value: ``(batch, n_heads, seq_k, head_dim)``.
            mask: Optional tensor broadcastable to ``(batch, n_heads, seq_q, seq_k)``;
                positions where ``mask == 0`` (or ``False``) are not attended to.

        Returns:
            ``(output, attn_weights)`` with shapes ``(batch, n_heads, seq_q, head_dim)``
            and ``(batch, n_heads, seq_q, seq_k)``.
        """
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            # finite min instead of -inf so fully-masked rows give a uniform softmax, not NaN
            scores = scores.masked_fill(mask == 0, torch.finfo(scores.dtype).min)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        output = torch.matmul(attn_weights, value)
        return output, attn_weights
