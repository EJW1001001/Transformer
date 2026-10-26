"""Minimal training loop with gradient clipping, validation and checkpointing."""

import dataclasses
from typing import Callable, Dict, Iterable, List, Optional

import torch
import torch.nn as nn

from .batch import forward_batch
from .loss import Loss
from .optimizer import Optimizer


class Trainer:
    """Train a GPT or seq2seq model on an iterable of batches.

    Batches follow :func:`~transformer.training.batch.forward_batch`: ``(inputs, targets)`` for
    decoder-only models or ``(src, tgt_in, tgt_out)`` for encoder-decoder models.

    Args:
        model: Model to train (moved to ``device``).
        optimizer: :class:`~transformer.training.Optimizer`.
        loss_fn: :class:`~transformer.training.Loss`.
        device: Defaults to CUDA when available, else CPU.
        grad_clip: Max global gradient norm, or ``None`` to disable clipping.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        loss_fn: Loss,
        device: Optional[torch.device] = None,
        grad_clip: Optional[float] = 1.0,
    ):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.grad_clip = grad_clip
        self.model.to(self.device)

    def train_step(self, batch) -> float:
        """One optimization step; returns the batch loss."""
        self.model.train()
        logits, targets = forward_batch(self.model, batch, self.device)
        loss = self.loss_fn(logits, targets)

        self.optimizer.zero_grad()
        loss.backward()
        if self.grad_clip is not None:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()

        return loss.item()

    def train_epoch(self, dataloader: Iterable, log_every: int = 100, log_fn: Optional[Callable] = None) -> float:
        """One pass over ``dataloader``; returns the mean batch loss.

        ``log_fn(i, loss)`` is called every ``log_every`` batches when given.
        """
        total_loss = 0.0
        n_batches = 0

        for i, batch in enumerate(dataloader):
            loss = self.train_step(batch)
            total_loss += loss
            n_batches += 1

            if log_fn is not None and i % log_every == 0:
                log_fn(i, loss)

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def evaluate(self, dataloader: Iterable) -> float:
        """Mean batch loss over ``dataloader`` in eval mode, without gradients."""
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        for batch in dataloader:
            logits, targets = forward_batch(self.model, batch, self.device)
            total_loss += self.loss_fn(logits, targets).item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def fit(
        self,
        train_loader: Iterable,
        epochs: int,
        val_loader: Optional[Iterable] = None,
        checkpoint_path: Optional[str] = None,
        verbose: bool = True,
    ) -> List[Dict[str, float]]:
        """Train for `epochs`. With `checkpoint_path`, saves the best validation model
        (or the latest one when there is no validation loader)."""
        history = []
        best_val = float("inf")

        for epoch in range(1, epochs + 1):
            record = {"epoch": epoch, "train_loss": self.train_epoch(train_loader)}

            if val_loader is not None:
                record["val_loss"] = self.evaluate(val_loader)
                if checkpoint_path is not None and record["val_loss"] < best_val:
                    best_val = record["val_loss"]
                    self.save_checkpoint(checkpoint_path)
            elif checkpoint_path is not None:
                self.save_checkpoint(checkpoint_path)

            history.append(record)
            if verbose:
                print("  ".join(f"{k} {v:.4f}" if k != "epoch" else f"epoch {v:3d}" for k, v in record.items()))

        return history

    def save_checkpoint(self, path: str):
        """Save model and optimizer state plus the config (as a dict) with ``torch.save``."""
        config = getattr(self.model, "config", None)
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "config": dataclasses.asdict(config) if dataclasses.is_dataclass(config) else None,
            },
            path,
        )

    def load_checkpoint(self, path: str):
        """Restore model and optimizer state written by :meth:`save_checkpoint`."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
