from typing import Optional

import torch

from .multi_head_attention import MultiHeadAttention


class SelfAttention(MultiHeadAttention):
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        kv_cache=None,
        start_pos: int = 0,
    ):
        return super().forward(x, x, x, mask=mask, kv_cache=kv_cache, start_pos=start_pos)
