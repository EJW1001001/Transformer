from typing import Optional

import torch

from .multi_head_attention import MultiHeadAttention


class CrossAttention(MultiHeadAttention):
    def forward(
        self,
        x: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        kv_cache=None,
        start_pos: int = 0,
        cross_cache=None,
    ):
        """`cross_cache` (a CrossAttentionCache) stores the memory K/V after the first call; later calls
        reuse them without touching w_k / w_v, so `memory` may then be None. RoPE is not applied to
        cross-attention keys."""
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
