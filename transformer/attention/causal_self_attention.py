from typing import Optional

import torch

from .self_attention import SelfAttention


class CausalSelfAttention(SelfAttention):
    @staticmethod
    def causal_mask(seq_len: int, device=None) -> torch.Tensor:
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        return mask.view(1, 1, seq_len, seq_len)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        kv_cache=None,
        start_pos: int = 0,
    ):
        seq_len = x.size(1)
        total_len = start_pos + seq_len
        causal = self.causal_mask(total_len, x.device)[:, :, start_pos:total_len, :total_len]
        if mask is not None:
            causal = causal * mask
        return super().forward(x, mask=causal, kv_cache=kv_cache, start_pos=start_pos)
