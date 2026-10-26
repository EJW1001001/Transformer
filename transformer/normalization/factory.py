import torch.nn as nn

from ..config.transformer_config import TransformerConfig
from .layer_norm import LayerNorm
from .rms_norm import RMSNorm


def build_norm(config: TransformerConfig) -> nn.Module:
    if config.norm_type == "rmsnorm":
        return RMSNorm(config.d_model, eps=config.norm_eps)
    return LayerNorm(config.d_model, eps=config.norm_eps, bias=config.use_bias)
