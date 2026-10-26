from typing import Optional

import torch
import torch.nn as nn

from ..config.transformer_config import TransformerConfig
from ..normalization.factory import build_norm
from .encoder_block import EncoderBlock


class Encoder(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.layers = nn.ModuleList(EncoderBlock(config) for _ in range(config.n_layers))
        self.norm = build_norm(config)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, mask=mask)
        return self.norm(x)
