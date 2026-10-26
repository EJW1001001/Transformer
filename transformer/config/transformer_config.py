"""Single dataclass holding every architecture hyper-parameter."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class TransformerConfig:
    """Hyper-parameters shared by all model classes.

    The same config builds a classic post-2017 Transformer (sinusoidal PE, LayerNorm, GELU)
    or a modern LLaMA-style stack (``position_encoding="rotary"``, ``norm_type="rmsnorm"``,
    ``activation="swiglu"``, ``n_kv_heads < n_heads``). All blocks are pre-norm.

    Attributes:
        vocab_size: Size of the token vocabulary (shared by source and target).
        d_model: Residual stream width.
        n_layers: Number of encoder layers (also decoder layers unless ``n_decoder_layers`` is set).
        n_decoder_layers: Number of decoder layers; defaults to ``n_layers``.
        n_heads: Number of query heads; must divide ``d_model``.
        n_kv_heads: Number of key/value heads (GQA/MQA); defaults to ``n_heads``; must divide it.
        d_ff: Hidden width of the feed-forward network.
        max_seq_len: Maximum sequence length (positional table and generation limit).
        dropout: Residual / embedding / FFN dropout.
        attention_dropout: Dropout on attention weights.
        activation: ``"gelu"``, ``"relu"`` or ``"swiglu"``.
        norm_type: ``"layernorm"`` or ``"rmsnorm"``.
        norm_eps: Epsilon of the normalization layers.
        position_encoding: ``"sinusoidal"`` (added to embeddings), ``"rotary"`` (applied to Q/K
            in self-attention) or ``"none"``.
        use_bias: Bias in linear layers and LayerNorm.
        tie_embeddings: Share the token embedding with the LM head (and, for seq2seq, between
            source and target embeddings).
        pad_token_id: Padding id; its embedding row is zero and it is ignored by the loss.
        rope_theta: RoPE base frequency.

    Raises:
        ValueError: On inconsistent head counts or unknown option strings.
    """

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
        """Per-head dimension, ``d_model // n_heads``."""
        return self.d_model // self.n_heads
