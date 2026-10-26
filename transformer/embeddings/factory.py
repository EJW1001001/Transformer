"""Builds the additive positional encoding selected by the config."""

from typing import Optional

import torch.nn as nn

from ..config.transformer_config import TransformerConfig
from .positional_encoding import PositionalEncoding


def build_positional_encoding(config: TransformerConfig) -> Optional[nn.Module]:
    """Return a :class:`PositionalEncoding` for ``"sinusoidal"``, else ``None``.

    Rotary embeddings are not additive; they are created inside the attention modules.
    """
    if config.position_encoding == "sinusoidal":
        return PositionalEncoding(config.d_model, config.max_seq_len, config.dropout)
    return None
