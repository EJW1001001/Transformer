from .multi_head_attention import MultiHeadAttention


class GroupedQueryAttention(MultiHeadAttention):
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
