"""Builds the feed-forward network selected by the config."""

import torch.nn as nn

from ..config.transformer_config import TransformerConfig
from .feed_forward import FeedForward
from .swiglu import SwiGLU


def build_ffn(config: TransformerConfig) -> nn.Module:
    """Return :class:`SwiGLU` for ``activation="swiglu"``, else a GELU/ReLU :class:`FeedForward`."""
    if config.activation == "swiglu":
        return SwiGLU(config.d_model, config.d_ff, dropout=config.dropout, bias=config.use_bias)
    return FeedForward(
        config.d_model, config.d_ff, dropout=config.dropout, activation=config.activation, bias=config.use_bias
    )
