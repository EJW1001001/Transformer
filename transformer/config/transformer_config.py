from dataclasses import dataclass
from typing import Optional


@dataclass
class TransformerConfig:
    vocab_size: int = 32000
    d_model: int = 512
    n_layers: int = 6
    n_decoder_layers: Optional[int] = None
    n_heads: int = 8
    n_kv_heads: Optional[int] = None
    d_ff: int = 2048
    max_seq_len: int = 2048
    dropout: float = 0.1
    attention_dropout: float = 0.0
    activation: str = "gelu"  # "gelu" | "swiglu"
    norm_type: str = "layernorm"  # "layernorm" | "rmsnorm"
    norm_eps: float = 1e-5
    position_encoding: str = "sinusoidal"  # "sinusoidal" | "rotary" | "none"
    use_bias: bool = True
    tie_embeddings: bool = False
    pad_token_id: int = 0
    rope_theta: float = 10000.0

    def __post_init__(self):
        if self.n_decoder_layers is None:
            self.n_decoder_layers = self.n_layers
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        if self.position_encoding not in ("sinusoidal", "rotary", "none"):
            raise ValueError(f"Unknown position_encoding: {self.position_encoding}")
        if self.norm_type not in ("layernorm", "rmsnorm"):
            raise ValueError(f"Unknown norm_type: {self.norm_type}")
        if self.activation not in ("gelu", "relu", "swiglu"):
            raise ValueError(f"Unknown activation: {self.activation}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads
