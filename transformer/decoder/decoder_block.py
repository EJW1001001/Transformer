"""One pre-norm decoder layer."""

from typing import Optional

import torch
import torch.nn as nn

from ..attention.causal_self_attention import CausalSelfAttention
from ..attention.cross_attention import CrossAttention
from ..config.transformer_config import TransformerConfig
from ..feed_forward.factory import build_ffn
from ..normalization.factory import build_norm


class DecoderBlock(nn.Module):
    """Pre-norm decoder layer::

        x = x + Dropout(CausalSelfAttention(Norm1(x)))
        x = x + Dropout(CrossAttention(Norm2(x), memory))   # only if use_cross_attention
        x = x + Dropout(FFN(Norm3(x)))

    With ``use_cross_attention=False`` this is a GPT block.

    Args:
        config: Model hyper-parameters.
        use_cross_attention: Include the encoder-decoder attention sub-layer.
    """

    def __init__(self, config: TransformerConfig, use_cross_attention: bool = True):
        super().__init__()
        self.use_cross_attention = use_cross_attention

        self.self_attn = CausalSelfAttention(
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

        if use_cross_attention:
            self.cross_attn = CrossAttention(
                d_model=config.d_model,
                n_heads=config.n_heads,
                n_kv_heads=config.n_kv_heads,
                dropout=config.attention_dropout,
                bias=config.use_bias,
            )
            self.norm2 = build_norm(config)

        self.ffn = build_ffn(config)
        self.norm3 = build_norm(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
        self_mask: Optional[torch.Tensor] = None,
        cross_mask: Optional[torch.Tensor] = None,
        kv_cache=None,
        start_pos: int = 0,
        cross_kv_cache=None,
    ) -> torch.Tensor:
        """Apply the layer.

        Args:
            x: ``(batch, seq, d_model)`` decoder states for the new positions.
            memory: Encoder output ``(batch, seq_src, d_model)``; required when cross-attention
                is enabled unless ``cross_kv_cache`` is already filled.
            self_mask: Target padding mask broadcastable to ``(batch, 1, seq, start_pos + seq)``;
                the causal mask is added internally.
            cross_mask: Source padding mask broadcastable to ``(batch, 1, seq, seq_src)``.
            kv_cache: Self-attention :class:`~transformer.generation.KVCache` for this layer.
            start_pos: Absolute position of ``x[:, 0]``.
            cross_kv_cache: :class:`~transformer.generation.CrossAttentionCache` for this layer.

        Returns:
            ``(batch, seq, d_model)``.
        """
        attn_out, _ = self.self_attn(self.norm1(x), mask=self_mask, kv_cache=kv_cache, start_pos=start_pos)
        x = x + self.dropout(attn_out)

        if self.use_cross_attention:
            if memory is None and (cross_kv_cache is None or not cross_kv_cache.is_filled):
                raise ValueError("memory must be provided when use_cross_attention=True")
            cross_out, _ = self.cross_attn(self.norm2(x), memory, mask=cross_mask, cross_cache=cross_kv_cache)
            x = x + self.dropout(cross_out)

        ffn_out = self.ffn(self.norm3(x))
        x = x + self.dropout(ffn_out)
        return x
