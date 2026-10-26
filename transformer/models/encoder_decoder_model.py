from typing import List, Optional

import torch
import torch.nn as nn

from ..config.transformer_config import TransformerConfig
from ..embeddings.token_embedding import TokenEmbedding
from ..embeddings.factory import build_positional_encoding
from ..encoder.encoder import Encoder
from ..decoder.decoder import Decoder
from .utils import init_weights


class EncoderDecoderModel(nn.Module):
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
        memory = self.encode(src_ids, src_mask)
        return self.decode(tgt_ids, memory, tgt_mask=tgt_mask, memory_mask=memory_mask)
