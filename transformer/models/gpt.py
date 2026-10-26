from typing import List, Optional

import torch
import torch.nn as nn

from ..config.transformer_config import TransformerConfig
from .decoder_only_model import DecoderOnlyModel
from ..output.lm_head import LMHead
from .utils import init_weights


class GPT(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.model = DecoderOnlyModel(config)

        tied = self.model.token_embedding.embedding if config.tie_embeddings else None
        self.lm_head = LMHead(config.d_model, config.vocab_size, tied_embedding=tied, bias=False)
        init_weights(self, config, n_blocks=config.n_decoder_layers)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        kv_caches: Optional[List] = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        hidden = self.model(input_ids, attention_mask=attention_mask, kv_caches=kv_caches, start_pos=start_pos)
        return self.lm_head(hidden)
