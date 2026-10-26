import math
from typing import Tuple

import torch


class Metrics:
    @staticmethod
    def perplexity(loss: float) -> float:
        return math.exp(loss) if loss < 20 else float("inf")

    @staticmethod
    def token_counts(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = 0) -> Tuple[int, int]:
        """Return (correct, total) over non-ignored target tokens."""
        mask = targets != ignore_index
        correct = ((logits.argmax(dim=-1) == targets) & mask).sum().item()
        return correct, mask.sum().item()

    @staticmethod
    def token_accuracy(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = 0) -> float:
        correct, total = Metrics.token_counts(logits, targets, ignore_index)
        return correct / total if total > 0 else 0.0
