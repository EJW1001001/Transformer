"""Next-token sampling strategies."""

from typing import Optional

import torch
import torch.nn.functional as F


class Sampler:
    """Greedy, temperature, top-k and nucleus (top-p) sampling.

    ``temperature == 0`` means greedy decoding. Top-k is applied before top-p; the
    highest-probability token is always kept by top-p.

    Args:
        temperature: Logit divisor (``0`` = argmax).
        top_k: Keep only the ``top_k`` highest logits.
        top_p: Keep the smallest set of tokens whose cumulative probability exceeds ``top_p``.
    """

    def __init__(self, temperature: float = 1.0, top_k: Optional[int] = None, top_p: Optional[float] = None):
        if temperature < 0:
            raise ValueError("temperature must be >= 0")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be >= 1")
        if top_p is not None and not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        """``(batch, vocab_size)`` logits -> ``(batch, 1)`` sampled token ids."""
        if self.temperature == 0:
            return logits.argmax(dim=-1, keepdim=True)

        logits = logits / self.temperature

        if self.top_k is not None:
            top_k = min(self.top_k, logits.size(-1))
            values, _ = torch.topk(logits, top_k)
            logits = logits.masked_fill(logits < values[..., -1, None], float("-inf"))

        if self.top_p is not None:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

            remove_sorted = cumulative_probs > self.top_p
            remove_sorted[..., 1:] = remove_sorted[..., :-1].clone()
            remove_sorted[..., 0] = False

            remove = torch.zeros_like(remove_sorted).scatter(-1, sorted_indices, remove_sorted)
            logits = logits.masked_fill(remove, float("-inf"))

        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)
