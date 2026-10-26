from typing import Optional

import torch.nn as nn

from ..config.transformer_config import TransformerConfig
from .positional_encoding import PositionalEncoding


def build_positional_encoding(config: TransformerConfig) -> Optional[nn.Module]:
    if config.position_encoding == "sinusoidal":
        return PositionalEncoding(config.d_model, config.max_seq_len, config.dropout)
    return None
