"""Scaled token embedding."""

import math

import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """Lookup table multiplied by ``sqrt(d_model)`` (as in Vaswani et al.).

    The scaling keeps embeddings on the same scale as the sinusoidal encoding; see
    :func:`transformer.models.utils.init_weights` for the matching init.

    Args:
        vocab_size: Number of tokens.
        d_model: Embedding width.
        pad_token_id: Row kept at zero and excluded from gradient updates.
    """

    def __init__(self, vocab_size: int, d_model: int, pad_token_id: int = 0):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """``(batch, seq)`` int ids -> ``(batch, seq, d_model)`` embeddings."""
        return self.embedding(token_ids) * math.sqrt(self.d_model)
