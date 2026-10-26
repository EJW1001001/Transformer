from typing import Optional, Tuple

import torch

from .attention import Attention
from .scaled_dot_product_attention import ScaledDotProductAttention
from ..embeddings.rotary_positional_embedding import RotaryPositionalEmbedding


class MultiHeadAttention(Attention):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        dropout: float = 0.0,
        bias: bool = True,
        use_rotary: bool = False,
        max_seq_len: int = 2048,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        if n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // self.n_kv_heads

        self.w_q = torch.nn.Linear(d_model, n_heads * self.head_dim, bias=bias)
        self.w_k = torch.nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=bias)
        self.w_v = torch.nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=bias)
        self.w_o = torch.nn.Linear(n_heads * self.head_dim, d_model, bias=bias)

        self.attention = ScaledDotProductAttention(dropout=dropout)

        self.use_rotary = use_rotary
        self.rotary = (
            RotaryPositionalEmbedding(self.head_dim, max_seq_len, rope_theta) if use_rotary else None
        )

    def _split_heads(self, x: torch.Tensor, n_heads: int) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        x = x.view(batch, seq_len, n_heads, self.head_dim)
        return x.transpose(1, 2)

    def project_kv(self, key: torch.Tensor, value: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project key/value inputs to (batch, n_kv_heads, seq, head_dim) (no rotary, no GQA repeat)."""
        k = self._split_heads(self.w_k(key), self.n_kv_heads)
        v = self._split_heads(self.w_v(value), self.n_kv_heads)
        return k, v

    @staticmethod
    def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
        if n_rep == 1:
            return x
        batch, n_kv_heads, seq_len, head_dim = x.shape
        x = x[:, :, None, :, :].expand(batch, n_kv_heads, n_rep, seq_len, head_dim)
        return x.reshape(batch, n_kv_heads * n_rep, seq_len, head_dim)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        kv_cache=None,
        start_pos: int = 0,
        precomputed_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """`precomputed_kv` is an optional (k, v) pair of shape (batch, n_kv_heads, seq, head_dim), already
        projected (and not yet repeated for GQA). When given, `key`/`value` are ignored, w_k/w_v are not
        evaluated, and no rotary / kv_cache update is applied to k and v."""
        q = self._split_heads(self.w_q(query), self.n_heads)
        if precomputed_kv is None:
            k, v = self.project_kv(key, value)
        else:
            k, v = precomputed_kv

        if self.use_rotary:
            seq_len = q.size(2)
            cos, sin = self.rotary(start_pos + seq_len, device=q.device)
            cos, sin = cos[start_pos : start_pos + seq_len], sin[start_pos : start_pos + seq_len]
            q = RotaryPositionalEmbedding.apply_rotary(q, cos, sin)
            if precomputed_kv is None:
                k = RotaryPositionalEmbedding.apply_rotary(k, cos, sin)

        if kv_cache is not None and precomputed_kv is None:
            k, v = kv_cache.update(k, v)

        k = self._repeat_kv(k, self.n_rep)
        v = self._repeat_kv(v, self.n_rep)

        out, attn_weights = self.attention(q, k, v, mask)

        batch, _, seq_len, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, self.n_heads * self.head_dim)
        return self.w_o(out), attn_weights
