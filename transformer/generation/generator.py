"""Autoregressive generation loop for GPT and encoder-decoder models."""

from typing import Optional

import torch

from .kv_cache import CrossAttentionCache, KVCache
from .sampler import Sampler


class Generator:
    """Autoregressive generation for decoder-only models (GPT) and encoder-decoder models (Transformer).

    Decoder-only: `input_ids` is the prompt; the returned tensor is prompt + generated tokens.
    Encoder-decoder: `input_ids` is the source; the returned tensor is <bos> + generated target tokens.
    Sequences that emit `eos_token_id` are padded with `pad_token_id` until the whole batch is done.

    With ``use_cache=True`` the prompt is processed once and then one token per step, using a
    :class:`KVCache` per decoder layer (and a :class:`CrossAttentionCache` per layer for seq2seq,
    so the encoder memory is projected only once). Greedy outputs are identical with and
    without the cache; this is covered by the test-suite.

    Args:
        model: A :class:`~transformer.GPT` or :class:`~transformer.Transformer` (anything with a
            ``config`` and either ``forward(ids, kv_caches, start_pos)`` or ``encode``/``decode``).
        sampler: Token sampler; defaults to ``Sampler()`` (temperature 1).
        eos_token_id: Stop token; generation stops early once every row emitted it.
        bos_token_id: Decoder start token (required for encoder-decoder models).
        pad_token_id: Filler after EOS; defaults to ``model.config.pad_token_id``.
    """

    def __init__(
        self,
        model,
        sampler: Optional[Sampler] = None,
        eos_token_id: Optional[int] = None,
        bos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
    ):
        self.model = model
        self.sampler = sampler or Sampler()
        self.eos_token_id = eos_token_id
        self.bos_token_id = bos_token_id
        self.pad_token_id = pad_token_id if pad_token_id is not None else model.config.pad_token_id
        self.is_seq2seq = hasattr(model, "encode") and hasattr(model, "decode")

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 50, use_cache: bool = True) -> torch.Tensor:
        """Generate up to ``max_new_tokens`` tokens (model is put in eval mode temporarily).

        Args:
            input_ids: ``(batch, seq)`` prompt (decoder-only) or source ids (seq2seq).
            max_new_tokens: Maximum number of tokens to append.
            use_cache: Use KV caching (faster; same result).

        Returns:
            ``(batch, seq + n)`` for decoder-only, ``(batch, 1 + n)`` for seq2seq, ``n <= max_new_tokens``.

        Raises:
            ValueError: If the total length exceeds ``config.max_seq_len`` or ``bos_token_id``
                is missing for a seq2seq model.
        """
        was_training = self.model.training
        self.model.eval()
        try:
            return self._generate(input_ids, max_new_tokens, use_cache)
        finally:
            self.model.train(was_training)

    def _generate(self, input_ids: torch.Tensor, max_new_tokens: int, use_cache: bool) -> torch.Tensor:
        config = self.model.config
        device = input_ids.device
        batch_size = input_ids.size(0)
        cross_kv_caches = None  # seq2seq only: memory K/V per decoder layer, computed once per generate()

        if self.is_seq2seq:
            if self.bos_token_id is None:
                raise ValueError("bos_token_id is required to generate with an encoder-decoder model")
            memory_mask = self.model.make_pad_mask(input_ids)
            memory = self.model.encode(input_ids, src_mask=memory_mask)
            generated = torch.full((batch_size, 1), self.bos_token_id, dtype=input_ids.dtype, device=device)

            def step(tokens, kv_caches, start_pos):
                return self.model.decode(
                    tokens,
                    memory,
                    memory_mask=memory_mask,
                    kv_caches=kv_caches,
                    start_pos=start_pos,
                    cross_kv_caches=cross_kv_caches,
                )
        else:
            generated = input_ids

            def step(tokens, kv_caches, start_pos):
                return self.model(tokens, kv_caches=kv_caches, start_pos=start_pos)

        total_len = generated.size(1) + max_new_tokens
        if total_len > config.max_seq_len:
            raise ValueError(f"prompt + max_new_tokens ({total_len}) exceeds max_seq_len ({config.max_seq_len})")

        kv_caches = None
        if use_cache:
            dtype = next(self.model.parameters()).dtype
            kv_caches = [
                KVCache(batch_size, config.n_kv_heads, total_len, config.head_dim, device=device, dtype=dtype)
                for _ in range(config.n_decoder_layers)
            ]
            if self.is_seq2seq:
                cross_kv_caches = [CrossAttentionCache() for _ in range(config.n_decoder_layers)]

        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        current = generated
        start_pos = 0

        for _ in range(max_new_tokens):
            logits = step(current, kv_caches, start_pos)
            next_token = self.sampler(logits[:, -1, :])

            if self.eos_token_id is not None:
                next_token = next_token.masked_fill(finished.unsqueeze(-1), self.pad_token_id)
                finished = finished | (next_token.squeeze(-1) == self.eos_token_id)

            generated = torch.cat([generated, next_token], dim=1)

            if self.eos_token_id is not None and bool(finished.all()):
                break

            if use_cache:
                start_pos += current.size(1)
                current = next_token
            else:
                current = generated

        return generated
