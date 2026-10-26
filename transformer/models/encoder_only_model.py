"""BERT-style encoder-only model (no output head)."""

from typing import Optional

import torch
import torch.nn as nn

from ..config.transformer_config import TransformerConfig
from ..embeddings.factory import build_positional_encoding
from ..embeddings.token_embedding import TokenEmbedding
from ..encoder.encoder import Encoder
from .utils import init_weights


class EncoderOnlyModel(nn.Module):
    """Token embedding + positional encoding + :class:`~transformer.encoder.Encoder`.

    Returns hidden states; add your own task head (classification, MLM, ...).
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.token_embedding = TokenEmbedding(config.vocab_size, config.d_model, config.pad_token_id)
        self.positional_encoding = build_positional_encoding(config)
        self.encoder = Encoder(config)
        init_weights(self, config, n_blocks=config.n_layers)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Encode a batch.

        Args:
            input_ids: ``(batch, seq)`` token ids.
            attention_mask: Optional ``(batch, seq)`` with 1 for real tokens and 0 for padding.

        Returns:
            ``(batch, seq, d_model)`` hidden states.
        """
        x = self.token_embedding(input_ids)
        if self.positional_encoding is not None:
            x = self.positional_encoding(x)

        mask = None
        if attention_mask is not None:
            mask = attention_mask[:, None, None, :]

        return self.encoder(x, mask=mask)
