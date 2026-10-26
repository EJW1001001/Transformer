"""Stateless metric helpers."""

import math
from typing import Tuple

import torch


class Metrics:
    """Perplexity and token accuracy helpers."""

    @staticmethod
    def perplexity(loss: float) -> float:
        """``exp(loss)``, returning ``inf`` for ``loss >= 20`` to avoid overflow noise."""
        return math.exp(loss) if loss < 20 else float("inf")

    @staticmethod
    def token_counts(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = 0) -> Tuple[int, int]:
        """Return (correct, total) over non-ignored target tokens."""
        mask = targets != ignore_index
        correct = ((logits.argmax(dim=-1) == targets) & mask).sum().item()
        return correct, mask.sum().item()

    @staticmethod
    def token_accuracy(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = 0) -> float:
        """Fraction of non-ignored targets predicted correctly by argmax (``0.0`` if none)."""
        correct, total = Metrics.token_counts(logits, targets, ignore_index)
        return correct / total if total > 0 else 0.0
