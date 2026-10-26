"""Encoder-decoder Transformer with an LM head and automatic padding masks."""

from typing import List, Optional

import torch
import torch.nn as nn

from ..config.transformer_config import TransformerConfig
from ..models.encoder_decoder_model import EncoderDecoderModel
from ..models.utils import init_weights
from ..output.lm_head import LMHead


class Transformer(nn.Module):
    """Encoder-decoder Transformer with an LM head (seq2seq).

    Padding masks are derived automatically from `config.pad_token_id`; the causal mask of the
    decoder self-attention is built inside CausalSelfAttention.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.model = EncoderDecoderModel(config)

        tied = self.model.tgt_embedding.embedding if config.tie_embeddings else None
        self.lm_head = LMHead(config.d_model, config.vocab_size, tied_embedding=tied, bias=False)
        init_weights(self, config, n_blocks=max(config.n_layers, config.n_decoder_layers))

    def make_pad_mask(self, ids: torch.Tensor) -> torch.Tensor:
        """``(batch, seq)`` ids -> ``(batch, 1, 1, seq)`` boolean mask, ``True`` for non-pad tokens."""
        return (ids != self.config.pad_token_id)[:, None, None, :]

    def encode(self, src_ids: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``(batch, seq_src)`` ids -> ``(batch, seq_src, d_model)`` memory (pad mask built if omitted)."""
        if src_mask is None:
            src_mask = self.make_pad_mask(src_ids)
        return self.model.encode(src_ids, src_mask)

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
        """Decode and project to logits.

        Unlike :meth:`forward`, no masks are derived automatically here: pass ``memory_mask``
        when the source is padded. Arguments are as in
        :meth:`transformer.models.EncoderDecoderModel.decode`.

        Returns:
            ``(batch, seq_tgt, vocab_size)`` logits.
        """
        hidden = self.model.decode(
            tgt_ids,
            memory,
            tgt_mask=tgt_mask,
            memory_mask=memory_mask,
            kv_caches=kv_caches,
            start_pos=start_pos,
            cross_kv_caches=cross_kv_caches,
        )
        return self.lm_head(hidden)

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_ids: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Teacher-forced forward pass.

        Args:
            src_ids: ``(batch, seq_src)`` source ids.
            tgt_ids: ``(batch, seq_tgt)`` decoder input ids (usually ``<bos> + target[:-1]``).
            src_mask: Defaults to the source padding mask.
            tgt_mask: Defaults to the target padding mask (causal mask is always added).
            memory_mask: Defaults to ``src_mask``.

        Returns:
            ``(batch, seq_tgt, vocab_size)`` logits.
        """
        if src_mask is None:
            src_mask = self.make_pad_mask(src_ids)
        if memory_mask is None:
            memory_mask = src_mask
        if tgt_mask is None:
            tgt_mask = self.make_pad_mask(tgt_ids)
        memory = self.model.encode(src_ids, src_mask)
        return self.decode(tgt_ids, memory, tgt_mask=tgt_mask, memory_mask=memory_mask)
