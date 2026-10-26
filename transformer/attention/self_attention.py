"""Bidirectional self-attention (used by the encoder)."""

from typing import Optional, Tuple

import torch

from .multi_head_attention import MultiHeadAttention


class SelfAttention(MultiHeadAttention):
    """Multi-head attention where queries, keys and values all come from ``x``."""

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        kv_cache=None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Attend from ``x`` to itself.

        Args:
            x: ``(batch, seq, d_model)``.
            mask: Broadcastable to ``(batch, n_heads, seq, seq)``; zeros are masked out
                (typically a padding mask of shape ``(batch, 1, 1, seq)``).
            kv_cache: Optional KV cache, see :meth:`MultiHeadAttention.forward`.
            start_pos: Absolute position of ``x[:, 0]``.

        Returns:
            ``(output, attn_weights)``: ``(batch, seq, d_model)``, ``(batch, n_heads, seq, seq)``.
        """
        return super().forward(x, x, x, mask=mask, kv_cache=kv_cache, start_pos=start_pos)
