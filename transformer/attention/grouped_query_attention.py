"""Grouped-query attention (Ainslie et al., 2023)."""

from .multi_head_attention import MultiHeadAttention


class GroupedQueryAttention(MultiHeadAttention):
    """Explicit GQA module: :class:`MultiHeadAttention` with strictly fewer K/V heads than Q heads.

    The model blocks use ``MultiHeadAttention`` subclasses with ``config.n_kv_heads`` directly;
    this class exists as a self-documenting standalone entry point and enforces
    ``n_kv_heads < n_heads``. Input/output shapes are the same as ``MultiHeadAttention``.

    Raises:
        ValueError: If ``n_kv_heads >= n_heads`` or ``n_heads % n_kv_heads != 0``.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        use_rotary: bool = False,
        max_seq_len: int = 2048,
        rope_theta: float = 10000.0,
    ):
        if n_kv_heads >= n_heads:
            raise ValueError("GroupedQueryAttention requires n_kv_heads < n_heads")
        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            dropout=dropout,
            bias=bias,
            use_rotary=use_rotary,
            max_seq_len=max_seq_len,
            rope_theta=rope_theta,
        )
