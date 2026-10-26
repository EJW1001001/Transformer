"""Weight initialization and parameter counting helpers."""

import torch
import torch.nn as nn

from ..config.transformer_config import TransformerConfig

_RESIDUAL_PROJECTIONS = ("w_o.weight", "ffn.linear2.weight", "ffn.w_down.weight")


def init_weights(model: nn.Module, config: TransformerConfig, n_blocks: int) -> None:
    """GPT-2 style init. Embeddings use std d_model**-0.5 so that TokenEmbedding's sqrt(d_model)
    scaling yields unit variance; residual output projections are shrunk by 1/sqrt(2 * n_blocks)."""
    std = 0.02
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    # Embeddings go last so tied LM-head weights end up with the embedding init.
    for module in model.modules():
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=config.d_model ** -0.5)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    residual_std = std / (2 * n_blocks) ** 0.5
    for name, param in model.named_parameters():
        if name.endswith(_RESIDUAL_PROJECTIONS):
            nn.init.normal_(param, mean=0.0, std=residual_std)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters (tied weights are counted once)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
