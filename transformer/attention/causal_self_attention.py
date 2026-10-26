"""Causal (autoregressive) self-attention used by the decoder."""

from typing import Optional, Tuple

import torch

from .self_attention import SelfAttention


class CausalSelfAttention(SelfAttention):
    """Self-attention where position ``i`` may only attend to positions ``<= i``.

    The causal mask is built internally and combined (multiplied) with any user mask,
    so callers only pass padding masks.
    """

    @staticmethod
    def causal_mask(seq_len: int, device=None) -> torch.Tensor:
        """Lower-triangular ones mask of shape ``(1, 1, seq_len, seq_len)`` (1 = visible)."""
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        return mask.view(1, 1, seq_len, seq_len)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        kv_cache=None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Causally attend over ``x`` (and any cached prefix).

        Args:
            x: New tokens, ``(batch, seq, d_model)``.
            mask: Optional padding mask broadcastable to ``(batch, 1, seq, start_pos + seq)``.
            kv_cache: Optional KV cache holding the previous ``start_pos`` positions.
            start_pos: Absolute position of ``x[:, 0]``. The causal mask rows
                ``start_pos .. start_pos + seq - 1`` are used, so the new queries see the
                whole cached prefix plus themselves.

        Returns:
            ``(output, attn_weights)``: ``(batch, seq, d_model)``,
            ``(batch, n_heads, seq, start_pos + seq)``.
        """
        seq_len = x.size(1)
        total_len = start_pos + seq_len
        causal = self.causal_mask(total_len, x.device)[:, :, start_pos:total_len, :total_len]
        if mask is not None:
            causal = causal * mask
        return super().forward(x, mask=causal, kv_cache=kv_cache, start_pos=start_pos)
