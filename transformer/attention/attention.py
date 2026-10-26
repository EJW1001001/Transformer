"""Abstract base class shared by every attention module in the package."""

from abc import ABC, abstractmethod

import torch.nn as nn


class Attention(nn.Module, ABC):
    """Marker base class for attention layers.

    Subclasses implement ``forward`` and return ``(output, attn_weights)`` where ``output``
    has shape ``(batch, seq_q, d_model)`` and ``attn_weights`` has shape
    ``(batch, n_heads, seq_q, seq_k)``.
    """

    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(self, *args, **kwargs):
        """Compute attention; see concrete subclasses for the signature."""
        raise NotImplementedError
