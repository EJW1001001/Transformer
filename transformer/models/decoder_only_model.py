"""Decoder-only stack (GPT body, without the LM head)."""

from typing import List, Optional

import torch
import torch.nn as nn

from ..config.transformer_config import TransformerConfig
from ..decoder.decoder import Decoder
from ..embeddings.factory import build_positional_encoding
from ..embeddings.token_embedding import TokenEmbedding
from .utils import init_weights


class DecoderOnlyModel(nn.Module):
    """Token embedding + positional encoding + causal :class:`~transformer.decoder.Decoder`
    without cross-attention."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.token_embedding = TokenEmbedding(config.vocab_size, config.d_model, config.pad_token_id)
        self.positional_encoding = build_positional_encoding(config)
        self.decoder = Decoder(config, use_cross_attention=False)
        init_weights(self, config, n_blocks=config.n_decoder_layers)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        kv_caches: Optional[List] = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        """Compute hidden states.

        Args:
            input_ids: ``(batch, seq)`` token ids (only the new tokens when using caches).
            attention_mask: Optional ``(batch, start_pos + seq)`` padding mask (1 = keep).
            kv_caches: One :class:`~transformer.generation.KVCache` per layer, or ``None``.
            start_pos: Absolute position of ``input_ids[:, 0]``.

        Returns:
            ``(batch, seq, d_model)`` hidden states.
        """
        x = self.token_embedding(input_ids)
        if self.positional_encoding is not None:
            x = self.positional_encoding(x, start_pos=start_pos)

        mask = None
        if attention_mask is not None:
            mask = attention_mask[:, None, None, :]

        return self.decoder(x, memory=None, self_mask=mask, kv_caches=kv_caches, start_pos=start_pos)
