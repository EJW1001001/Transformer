"""Stack of decoder layers with a final normalization."""

from typing import List, Optional

import torch
import torch.nn as nn

from ..config.transformer_config import TransformerConfig
from ..normalization.factory import build_norm
from .decoder_block import DecoderBlock


class Decoder(nn.Module):
    """``config.n_decoder_layers`` :class:`DecoderBlock` layers followed by a final norm.

    Args:
        config: Model hyper-parameters.
        use_cross_attention: ``True`` for seq2seq, ``False`` for decoder-only (GPT) models.
    """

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
        """Run all layers.

        Args:
            x: ``(batch, seq, d_model)``.
            memory: Encoder output ``(batch, seq_src, d_model)`` or ``None``.
            self_mask: Target padding mask (see :meth:`DecoderBlock.forward`).
            cross_mask: Source padding mask.
            kv_caches: One self-attention cache per layer, or ``None``.
            start_pos: Absolute position of ``x[:, 0]``.
            cross_kv_caches: One cross-attention cache per layer, or ``None``.

        Returns:
            ``(batch, seq, d_model)`` normalized hidden states.
        """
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
