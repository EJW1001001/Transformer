from typing import Optional

import torch
import torch.nn as nn


class LMHead(nn.Module):
    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        tied_embedding: Optional[nn.Embedding] = None,
        bias: bool = False,
    ):
        super().__init__()
        self.linear = nn.Linear(d_model, vocab_size, bias=bias)
        if tied_embedding is not None:
            self.linear.weight = tied_embedding.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)
