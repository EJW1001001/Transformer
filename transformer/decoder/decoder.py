from typing import List, Optional

import torch
import torch.nn as nn

from ..config.transformer_config import TransformerConfig
from ..normalization.factory import build_norm
from .decoder_block import DecoderBlock


class Decoder(nn.Module):
    def __init__(self, config: TransformerConfig, use_cross_attention: bool = True):
        super().__init__()
        self.layers = nn.ModuleList(
            DecoderBlock(config, use_cross_attention=use_cross_attention) for _ in range(config.n_decoder_layers)
        )
        self.norm = build_norm(config)

    def forward(
        self,
        x: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
        self_mask: Optional[torch.Tensor] = None,
        cross_mask: Optional[torch.Tensor] = None,
        kv_caches: Optional[List] = None,
        start_pos: int = 0,
        cross_kv_caches: Optional[List] = None,
    ) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            cache = kv_caches[i] if kv_caches is not None else None
            cross_cache = cross_kv_caches[i] if cross_kv_caches is not None else None
            x = layer(
                x,
                memory=memory,
                self_mask=self_mask,
                cross_mask=cross_mask,
                kv_cache=cache,
                start_pos=start_pos,
                cross_kv_cache=cross_cache,
            )
        return self.norm(x)
