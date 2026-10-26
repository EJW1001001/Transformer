import torch.nn as nn

from ..config.transformer_config import TransformerConfig
from .feed_forward import FeedForward
from .swiglu import SwiGLU


def build_ffn(config: TransformerConfig) -> nn.Module:
    if config.activation == "swiglu":
        return SwiGLU(config.d_model, config.d_ff, dropout=config.dropout, bias=config.use_bias)
    return FeedForward(
        config.d_model, config.d_ff, dropout=config.dropout, activation=config.activation, bias=config.use_bias
    )
