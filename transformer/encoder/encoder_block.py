"""One pre-norm encoder layer."""

from typing import Optional

import torch
import torch.nn as nn

from ..attention.self_attention import SelfAttention
from ..config.transformer_config import TransformerConfig
from ..feed_forward.factory import build_ffn
from ..normalization.factory import build_norm


class EncoderBlock(nn.Module):
    """Pre-norm encoder layer::

        x = x + Dropout(SelfAttention(Norm1(x)))
        x = x + Dropout(FFN(Norm2(x)))

    Self-attention is bidirectional and uses RoPE when ``config.position_encoding == "rotary"``.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.self_attn = SelfAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            dropout=config.attention_dropout,
            bias=config.use_bias,
            use_rotary=config.position_encoding == "rotary",
            max_seq_len=config.max_seq_len,
            rope_theta=config.rope_theta,
        )
        self.norm1 = build_norm(config)
        self.ffn = build_ffn(config)
        self.norm2 = build_norm(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Apply the layer.

        Args:
            x: ``(batch, seq, d_model)``.
            mask: Padding mask broadcastable to ``(batch, 1, seq, seq)``; zeros are ignored keys.

        Returns:
            ``(batch, seq, d_model)``.
        """
        attn_out, _ = self.self_attn(self.norm1(x), mask=mask)
        x = x + self.dropout(attn_out)
        ffn_out = self.ffn(self.norm2(x))
        x = x + self.dropout(ffn_out)
        return x
