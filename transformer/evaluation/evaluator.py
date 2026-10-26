"""Dataset-level evaluation loop."""

from typing import Iterable, Optional

import torch
import torch.nn as nn

from ..training.batch import forward_batch
from ..training.loss import Loss
from .metrics import Metrics


class Evaluator:
    """Token-weighted loss, perplexity and accuracy (padding tokens are ignored)."""

    def __init__(self, model: nn.Module, loss_fn: Loss, device: Optional[torch.device] = None):
        self.model = model
        self.loss_fn = loss_fn
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    @torch.no_grad()
    def evaluate(self, dataloader: Iterable) -> dict:
        """Return ``{"loss", "perplexity", "accuracy"}`` averaged over all non-pad target tokens."""
        self.model.eval()
        pad_id = self.loss_fn.pad_token_id
        total_loss = 0.0
        correct = 0
        total_tokens = 0

        for batch in dataloader:
            logits, targets = forward_batch(self.model, batch, self.device)
            n_tokens = (targets != pad_id).sum().item()
            if n_tokens == 0:
                continue

            total_loss += self.loss_fn(logits, targets).item() * n_tokens
            batch_correct, _ = Metrics.token_counts(logits, targets, pad_id)
            correct += batch_correct
            total_tokens += n_tokens

        avg_loss = total_loss / max(total_tokens, 1)
        return {
            "loss": avg_loss,
            "perplexity": Metrics.perplexity(avg_loss),
            "accuracy": correct / max(total_tokens, 1),
        }
