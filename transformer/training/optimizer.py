"""AdamW wrapper with warmup + cosine learning-rate schedule."""

import math
from typing import Optional

import torch


class Optimizer:
    """AdamW with linear warmup followed by cosine decay (if `total_steps` is given) or a constant lr.

    Weight decay is applied only to matrices (dim >= 2); biases and norm gains are excluded.
    """

    def __init__(
        self,
        params,
        lr: float = 3e-4,
        betas=(0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        warmup_steps: int = 0,
        total_steps: Optional[int] = None,
        min_lr_ratio: float = 0.1,
    ):
        params = [p for p in params if p.requires_grad]
        groups = [
            {"params": [p for p in params if p.ndim >= 2], "weight_decay": weight_decay},
            {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
        ]
        groups = [g for g in groups if g["params"]]
        self.optimizer = torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps)
        self.base_lr = lr
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = lr * min_lr_ratio
        self.step_num = 0

    def lr_at(self, step: int) -> float:
        """Learning rate for 1-based optimizer ``step``."""
        if self.warmup_steps > 0 and step <= self.warmup_steps:
            return self.base_lr * step / self.warmup_steps
        if self.total_steps is None:
            return self.base_lr
        progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))

    def step(self):
        """Advance the schedule, set the learning rate, then take an optimizer step."""
        self.step_num += 1
        lr = self.lr_at(self.step_num)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()

    def zero_grad(self):
        """Clear gradients (``set_to_none=True``)."""
        self.optimizer.zero_grad(set_to_none=True)

    @property
    def lr(self) -> float:
        """Current learning rate."""
        return self.optimizer.param_groups[0]["lr"]

    def state_dict(self) -> dict:
        """AdamW state plus the schedule step counter."""
        return {"optimizer": self.optimizer.state_dict(), "step_num": self.step_num}

    def load_state_dict(self, state: dict):
        """Inverse of :meth:`state_dict`."""
        self.optimizer.load_state_dict(state["optimizer"])
        self.step_num = state["step_num"]
