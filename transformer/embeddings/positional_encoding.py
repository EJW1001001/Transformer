"""Fixed sinusoidal positional encoding from "Attention Is All You Need" (Vaswani et al., 2017)."""

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Adds the fixed sinusoidal position signal to token embeddings.

    ``PE[pos, 2i] = sin(pos / 10000^(2i / d_model))`` and
    ``PE[pos, 2i + 1] = cos(pos / 10000^(2i / d_model))``. The table is precomputed for
    ``max_seq_len`` positions and stored as a non-persistent buffer (it is not saved in
    checkpoints because it is deterministic).

    Args:
        d_model: Embedding size. Odd sizes are supported (the last column is a sine).
        max_seq_len: Number of positions to precompute.
        dropout: Dropout applied after adding the encoding.
    """

    def __init__(self, d_model: int, max_seq_len: int = 2048, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        # For odd d_model there is one fewer cosine column than sine columns.
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """Add the encodings for positions ``start_pos .. start_pos + seq_len - 1``.

        Args:
            x: Embeddings of shape ``(batch, seq_len, d_model)``.
            start_pos: Absolute position of ``x[:, 0]`` (non-zero during cached decoding).

        Returns:
            Tensor of shape ``(batch, seq_len, d_model)``.

        Raises:
            ValueError: If the requested positions exceed ``max_seq_len``.
        """
        seq_len = x.size(1)
        if start_pos + seq_len > self.pe.size(1):
            raise ValueError(
                f"Sequence positions up to {start_pos + seq_len} exceed max_seq_len ({self.pe.size(1)})"
            )
        x = x + self.pe[:, start_pos : start_pos + seq_len]
        return self.dropout(x)
