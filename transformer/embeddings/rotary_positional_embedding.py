"""Rotary position embeddings (RoPE, Su et al., 2021)."""

import torch
import torch.nn as nn


class RotaryPositionalEmbedding(nn.Module):
    """Precomputed cos/sin tables for RoPE in the "rotate-half" (GPT-NeoX / LLaMA) layout.

    Dimension ``i`` and ``i + head_dim/2`` form a 2-D pair rotated by angle
    ``pos * theta^(-2i / head_dim)``, so ``q_m . k_n`` depends only on ``m - n``.
    The table grows on demand if a longer sequence is requested.

    Args:
        head_dim: Per-head size (must be even).
        max_seq_len: Initial table length.
        theta: Base frequency.
    """

    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for rotary embeddings")
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        """(Re)build the ``(seq_len, head_dim)`` cos/sin buffers."""
        t = torch.arange(seq_len, device=self.inv_freq.device).float()
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int, device=None):
        """Return ``(cos, sin)``, each ``(seq_len, head_dim)``, for positions ``0 .. seq_len - 1``."""
        if seq_len > self.cos_cached.size(0):
            self._build_cache(seq_len)
        cos = self.cos_cached[:seq_len]
        sin = self.sin_cached[:seq_len]
        if device is not None:
            cos, sin = cos.to(device), sin.to(device)
        return cos, sin

    @staticmethod
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        """Map ``[x1, x2] -> [-x2, x1]`` on the last dimension (same shape as ``x``)."""
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    @classmethod
    def apply_rotary(cls, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Rotate ``x``.

        Args:
            x: ``(batch, n_heads, seq, head_dim)``.
            cos: ``(seq, head_dim)``, already sliced to the positions of ``x``.
            sin: ``(seq, head_dim)``.

        Returns:
            Tensor with the same shape as ``x``.
        """
        # x: (batch, n_heads, seq_len, head_dim); cos/sin: (seq_len, head_dim)
        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]
        return x * cos + cls.rotate_half(x) * sin
