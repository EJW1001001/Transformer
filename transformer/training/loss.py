import torch
import torch.nn as nn


class Loss(nn.Module):
    def __init__(self, pad_token_id: int = 0, label_smoothing: float = 0.0):
        super().__init__()
        self.pad_token_id = pad_token_id
        self.criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id, label_smoothing=label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if not (targets != self.pad_token_id).any():
            # every target is padding: CrossEntropyLoss would return NaN (0/0); return a zero loss instead
            return logits.sum() * 0.0
        vocab_size = logits.size(-1)
        return self.criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))
