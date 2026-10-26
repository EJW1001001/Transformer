"""Pre-allocated key/value caches for incremental decoding."""

from typing import Optional, Tuple

import torch


class KVCache:
    """Self-attention K/V buffer for one layer.

    Buffers have shape ``(batch, n_kv_heads, max_seq_len, head_dim)``; with GQA only the
    ``n_kv_heads`` un-repeated heads are stored. Keys are stored *after* RoPE, so cached
    keys never need re-rotation.
    """

    def __init__(
        self,
        batch_size: int,
        n_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        device=None,
        dtype: torch.dtype = torch.float32,
    ):
        self.max_seq_len = max_seq_len
        self.cache_k = torch.zeros(batch_size, n_kv_heads, max_seq_len, head_dim, device=device, dtype=dtype)
        self.cache_v = torch.zeros(batch_size, n_kv_heads, max_seq_len, head_dim, device=device, dtype=dtype)
        self.seq_len = 0

    def update(self, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Append ``k``/``v`` of shape ``(batch, n_kv_heads, new, head_dim)``.

        Returns:
            Views of all cached keys/values so far, ``(batch, n_kv_heads, seq_len, head_dim)``.

        Raises:
            ValueError: If the cache would exceed ``max_seq_len``.
        """
        start = self.seq_len
        end = start + k.size(2)
        if end > self.max_seq_len:
            raise ValueError(f"KVCache overflow: {end} > max_seq_len ({self.max_seq_len})")
        self.cache_k[:, :, start:end] = k
        self.cache_v[:, :, start:end] = v
        self.seq_len = end
        return self.cache_k[:, :, :end], self.cache_v[:, :, :end]

    def reset(self):
        """Forget cached positions (buffers are reused, not zeroed)."""
        self.seq_len = 0


class CrossAttentionCache:
    """Holds the cross-attention K/V of a fixed encoder memory.

    Unlike KVCache it never appends: the first `update` stores (k, v); later calls return the stored
    tensors unchanged. Shapes are (batch, n_kv_heads, memory_len, head_dim). `reset()` empties it.
    """

    def __init__(self):
        self.k: Optional[torch.Tensor] = None
        self.v: Optional[torch.Tensor] = None

    @property
    def is_filled(self) -> bool:
        """Whether K/V have been stored."""
        return self.k is not None

    def update(self, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Store ``(k, v)`` on the first call; always return the stored pair."""
        if not self.is_filled:
            self.k, self.v = k, v
        return self.k, self.v

    def reset(self):
        """Empty the cache."""
        self.k = None
        self.v = None
