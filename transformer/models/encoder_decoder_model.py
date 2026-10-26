"""Encoder-decoder stack (seq2seq body, without the LM head)."""

from typing import List, Optional

import torch
import torch.nn as nn

from ..config.transformer_config import TransformerConfig
from ..decoder.decoder import Decoder
from ..embeddings.factory import build_positional_encoding
from ..embeddings.token_embedding import TokenEmbedding
from ..encoder.encoder import Encoder
from .utils import init_weights


class EncoderDecoderModel(nn.Module):
    """Source/target embeddings, a shared positional encoding, an
    :class:`~transformer.encoder.Encoder` and a :class:`~transformer.decoder.Decoder` with
    cross-attention. Masks are passed through as given (see :class:`~transformer.Transformer`
    for automatic padding masks).
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.src_embedding = TokenEmbedding(config.vocab_size, config.d_model, config.pad_token_id)
        # With tie_embeddings the source/target/output embeddings are one shared matrix (shared vocabulary).
        self.tgt_embedding = (
            self.src_embedding
            if config.tie_embeddings
            else TokenEmbedding(config.vocab_size, config.d_model, config.pad_token_id)
        )
        self.positional_encoding = build_positional_encoding(config)
        self.encoder = Encoder(config)
        self.decoder = Decoder(config, use_cross_attention=True)
        init_weights(self, config, n_blocks=max(config.n_layers, config.n_decoder_layers))

    def encode(self, src_ids: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``(batch, seq_src)`` ids -> ``(batch, seq_src, d_model)`` memory.

        ``src_mask`` is broadcastable to ``(batch, 1, seq_src, seq_src)`` (1 = keep).
        """
        x = self.src_embedding(src_ids)
        if self.positional_encoding is not None:
            x = self.positional_encoding(x)
        return self.encoder(x, mask=src_mask)

    def decode(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        kv_caches: Optional[List] = None,
        start_pos: int = 0,
        cross_kv_caches: Optional[List] = None,
    ) -> torch.Tensor:
        """Decode target tokens against ``memory``.

        Args:
            tgt_ids: ``(batch, seq_tgt)`` ids (only the new tokens when using caches).
            memory: ``(batch, seq_src, d_model)`` encoder output.
            tgt_mask: Target padding mask; the causal mask is applied internally.
            memory_mask: Source padding mask broadcastable to ``(batch, 1, seq_tgt, seq_src)``.
            kv_caches: Per-layer self-attention caches.
            start_pos: Absolute position of ``tgt_ids[:, 0]``.
            cross_kv_caches: Per-layer cross-attention caches.

        Returns:
            ``(batch, seq_tgt, d_model)`` hidden states.
        """
        x = self.tgt_embedding(tgt_ids)
        if self.positional_encoding is not None:
            x = self.positional_encoding(x, start_pos=start_pos)
        return self.decoder(
            x,
            memory=memory,
            self_mask=tgt_mask,
            cross_mask=memory_mask,
            kv_caches=kv_caches,
            start_pos=start_pos,
            cross_kv_caches=cross_kv_caches,
        )

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_ids: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode ``src_ids`` ``(batch, seq_src)`` and decode ``tgt_ids`` ``(batch, seq_tgt)``.

        Returns ``(batch, seq_tgt, d_model)`` hidden states.
        """
        memory = self.encode(src_ids, src_mask)
        return self.decode(tgt_ids, memory, tgt_mask=tgt_mask, memory_mask=memory_mask)
