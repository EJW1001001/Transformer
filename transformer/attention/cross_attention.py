"""Encoder-decoder cross-attention."""

from typing import Optional, Tuple

import torch

from .multi_head_attention import MultiHeadAttention


class CrossAttention(MultiHeadAttention):
    """Decoder queries attend to the encoder output (``memory``).

    RoPE is never applied to cross-attention keys (decoder blocks construct this module
    without ``use_rotary``), since query and memory positions live in different sequences.
    """

    def forward(
        self,
        x: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        kv_cache=None,
        start_pos: int = 0,
        cross_cache=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Attend from decoder states to encoder memory.

        Args:
            x: Decoder states, ``(batch, seq_q, d_model)``.
            memory: Encoder output, ``(batch, seq_src, d_model)``. May be ``None`` once
                ``cross_cache`` is filled.
            mask: Source padding mask broadcastable to ``(batch, 1, seq_q, seq_src)``.
            kv_cache: Unused in practice; forwarded for interface symmetry.
            start_pos: Forwarded to :meth:`MultiHeadAttention.forward`.
            cross_cache: Optional :class:`~transformer.generation.CrossAttentionCache`. The first
                call projects ``memory`` into K/V and stores them; later calls reuse them without
                evaluating ``w_k``/``w_v``, which saves one projection per layer per decoding step.

        Returns:
            ``(output, attn_weights)``: ``(batch, seq_q, d_model)``, ``(batch, n_heads, seq_q, seq_src)``.

        Raises:
            ValueError: If ``cross_cache`` is empty and ``memory`` is ``None``.
        """
        if cross_cache is None:
            return super().forward(x, memory, memory, mask=mask, kv_cache=kv_cache, start_pos=start_pos)

        if not cross_cache.is_filled:
            if memory is None:
                raise ValueError("memory must be provided the first time a CrossAttentionCache is used")
            k, v = self.project_kv(memory, memory)
            cross_cache.update(k, v)
        return super().forward(
            x,
            None,
            None,
            mask=mask,
            kv_cache=kv_cache,
            start_pos=start_pos,
            precomputed_kv=(cross_cache.k, cross_cache.v),
        )
