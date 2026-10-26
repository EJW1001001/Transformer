# Review report: Transformer

Branch: `claude/quality-review` (local only, not pushed). Reviewed against `QUALITY_STANDARDS.md`.

## Summary

The codebase was already in good shape. It is a clean, modular from-scratch Transformer with a
solid test-suite of 102 tests that all passed on arrival. The review:

* found and fixed **one real bug**: sinusoidal `PositionalEncoding` crashed for odd `d_model`.
* **verified the maths** of attention, masking, the causal mask, GQA grouping, KV-cache consistency, both positional encodings and the BPE round-trip. Each property is now pinned by an explicit test, and 28 tests were added (130 total).
* added **Google-style docstrings with tensor shapes** to every public module, class and function. A docstring-stripped AST comparison confirmed this changed no logic.
* added **CLI size flags** to the training examples (defaults unchanged) and smoke tests for all three examples.
* added `[project.optional-dependencies] dev`, pytest config and a ruff config. The code is ruff-clean.
* wrote a **README** with mermaid diagrams of the actual block structure, a quickstart that was executed verbatim, and run/test instructions.

No architecture, public APIs or default behaviour were changed.

## How to run & test (verified commands)

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch                 # see note below about the CPU index
pip install -e ".[dev]"           # pytest, numpy, ruff
pytest                            # 130 passed in ~4.5 s
ruff check .                      # All checks passed!
python examples/quickstart.py     # ~1 s
python examples/train_gpt.py      # ~7 s -> generated: "the cat sat on the mat ."
python examples/train_seq2seq.py  # ~15 s -> 100% val accuracy, reversals correct
python examples/train_gpt.py --epochs 1 --d-model 32 --n-heads 2 --d-ff 64 --repeat 2   # ~3 s
python examples/train_seq2seq.py --epochs 1 --steps-per-epoch 5 --batch-size 8 --d-model 32  # ~2 s
```

Environment used: Python 3.13, torch 2.14.1 (PyPI wheel), CPU only.

Note: `pip install torch --index-url https://download.pytorch.org/whl/cpu` could **not** be
used here because download.pytorch.org is blocked by this sandbox's network proxy (403). The
default PyPI wheel was installed instead and runs fine on CPU. The README still recommends the
CPU index for reviewers, since it is the smaller download.

## Test results before/after

| | Tests | Result |
|---|---|---|
| Before | 102 | 102 passed (4.5 s) |
| After | 130 | 130 passed (4.5 s) |

Existing tests were neither modified nor weakened. New files: `tests/test_math_correctness.py`
(25 tests) and `tests/test_examples.py` (3 tests).

## Bugs fixed

1. **`PositionalEncoding` crashed for odd `d_model`** (`transformer/embeddings/positional_encoding.py`).
   `pe[:, 1::2]` has `d_model // 2` columns but was assigned `ceil(d_model / 2)` cosine values,
   which raised a shape error. As a result, `GPT`, `Transformer` and `EncoderOnlyModel` could not be
   built with sinusoidal positions and an odd `d_model` (for example `d_model=9, n_heads=3`). The fix
   slices `div_term[: d_model // 2]` for the cosine columns. Regression tests:
   `test_sinusoidal_encoding_matches_formula[7]` and `test_odd_d_model_model_builds_and_runs`.
   Both failed before the fix and pass after.

## Mathematical-correctness audit

| Property | Finding | Test |
|---|---|---|
| Scaling by √d_k | Correct (`/ math.sqrt(query.size(-1))`) | `test_sdpa_matches_closed_form_with_sqrt_dk_scaling` |
| Mask applied before softmax | Correct. Uses `finfo.min` instead of `-inf`, so masked weights are exactly 0 and fully masked rows are uniform instead of NaN. This is deliberate and documented. | `test_sdpa_mask_zeroes_masked_weights_and_matches_torch`, `test_sdpa_fully_masked_row_is_finite` |
| Matches PyTorch reference | Equal to `F.scaled_dot_product_attention` with and without masks (atol 1e-6) | same |
| Causal mask shape | `(1, 1, T, T)` lower-triangular. With a cache, rows `start_pos:start_pos+T` over `start_pos+T` keys are used, which is correct. | `test_causal_mask_shape_and_triangularity`, `test_causal_self_attention_weights_are_lower_triangular` |
| GQA head grouping | Query head `h` uses KV head `h // n_rep` (consecutive grouping, same as LLaMA). `n_kv_heads == n_heads` is plain MHA. GQA equals MHA with replicated KV weights. | `test_gqa_equals_mha_with_replicated_kv_weights`, `test_mha_with_n_kv_heads_equal_n_heads_is_plain_mha`, `test_repeat_kv_groups_consecutive_query_heads` (+ existing `test_gqa_consecutive_query_heads_share_kv_head`) |
| KV cache vs no cache | Equal at module level for MHA/GQA/MQA with and without RoPE, and at model level for token-by-token decoding with sinusoidal PE. The cache stores un-repeated, post-RoPE keys, which is correct. | `test_causal_attention_cached_equals_uncached[*]`, `test_gpt_sinusoidal_cache_one_token_at_a_time_matches_full` (+ existing GPT/seq2seq cache tests) |
| Sinusoidal PE | Matches the paper formula elementwise. `start_pos` offset is correct. | `test_sinusoidal_encoding_matches_formula`, `test_sinusoidal_start_pos_offsets_positions` |
| RoPE | Rotate-half layout is correct, preserves norms, is the identity at position 0, scores depend only on relative position, and the table grows on demand | `test_rotary_preserves_norm_and_is_identity_at_position_zero`, `test_rotary_cache_grows_beyond_max_seq_len` (+ existing relative-position test) |
| BPE round-trip | Exact on randomized Unicode, including emoji and CJK, with and without special tokens | `test_bpe_roundtrip_random_unicode` (+ 25 existing BPE tests) |

## Quality changes

* `pyproject.toml`: added `description`, `readme`, `[project.optional-dependencies] dev = ["pytest>=7", "numpy", "ruff>=0.4"]`, `[tool.pytest.ini_options]` and a `[tool.ruff]` config (E, F, W, I, B, UP, C4, SIM; line length 120; `typing.Optional`/`List` kept for 3.9 support). **numpy** is in `dev` because `tests/test_review_regressions.py` imports it, and recent torch wheels no longer depend on numpy. Without it, a fresh `pip install -e . pytest` would fail that test file at collection.
* Imports sorted (ruff I001) across the package. One over-long signature in `training/batch.py` was wrapped.
* Added return type hints (`-> Tuple[torch.Tensor, torch.Tensor]`) to the `SelfAttention`, `CausalSelfAttention` and `CrossAttention` forwards.
* Examples: `train_gpt.py` / `train_seq2seq.py` gained `argparse` flags (`--epochs`, `--d-model`, `--n-layers`, `--n-heads`, `--d-ff`, plus `--repeat` or `--steps-per-epoch` / `--batch-size`). `main(argv=None)` makes them testable. Default runs were re-checked and produce the same numbers as before.
* No bare `except`, dead code, commented-out blocks or stray debug prints were found. The only `print` in the library is `Trainer.fit(verbose=True)` logging, which is intended.

## Documentation added

* `README.md`: summary, feature table, tech stack, two mermaid diagrams (the encoder/decoder blocks exactly as implemented: pre-norm, three sub-layers in the decoder, caches; and the attention data flow including GQA repeat and RoPE), project tree, setup, a quickstart executed verbatim, examples table with measured runtimes, a testing section listing what the tests check, and known limitations / roadmap.
* Docstrings (Google style, with tensor shapes) on every public module, class and function in `transformer/` and on the example functions. A docstring-stripped AST diff against the pre-docstring tree showed only the intended type-hint changes.
* No `.env.example`: the project uses no environment variables or secrets.
* No `docs/ARCHITECTURE.md`: this is a single-layer library, not a multi-service app, so the architecture section in the README covers it.

## Architecture notes

* The structure matches the README. The dependency direction is clean: `config` ← `embeddings` / `normalization` / `feed_forward` / `attention` ← `encoder` / `decoder` ← `models` ← `transformer` / `generation` / `training` / `evaluation`. No cycles, and no layer reaches upward.
* Every attention variant subclasses `MultiHeadAttention`. GQA is a constructor argument, so the model blocks never use `GroupedQueryAttention` directly. That class is a thin validating wrapper exported for standalone use. It is not orphaned, but it is redundant with `MultiHeadAttention(n_kv_heads=...)`. This is now documented in its docstring.
* `init_weights` runs more than once for `GPT` / `Transformer`: once in the inner model, then again in the wrapper. The second pass overwrites the first, so the result is correct, but the first pass is wasted work. This is harmless and was left as is.
* `CrossAttention.forward` accepts `kv_cache`/`start_pos` only for interface symmetry, since decoder blocks never pass them. This is documented.

## Unfinished / TODO items found

* There are no `TODO` / `FIXME` markers in the code.
* Functional gaps (also listed in the README):
  * `Generator` takes no attention mask for decoder-only models, so batched prompts must have equal length.
  * There is no beam search, AMP or distributed training.
  * There is no fast attention path.

## Recommended, not done

These are bigger than the "small local changes" allowed by the ground rules.

1. **Left-padding support in `Generator`**: accept an `attention_mask` for GPT prompts and carry it through the cached steps (`DecoderOnlyModel` already accepts a `(batch, start_pos + seq)` mask).
2. **Optional `F.scaled_dot_product_attention` fast path** in `ScaledDotProductAttention` when weights are not needed (FlashAttention / memory-efficient kernels). It is behaviour-equivalent, as the new tests show.
3. **Initialize weights once** by moving `init_weights` out of the inner models or guarding it, to avoid the double init described above. This changes the RNG stream, so outputs for a fixed seed would change.
4. **Validate custom `special_tokens`** in `Vocabulary`: the `*_id` properties assume `<pad>/<unk>/<bos>/<eos>` exist, and a custom list without them fails late with `KeyError`.
5. Add a CI workflow (GitHub Actions running `ruff check` and `pytest` on the CPU torch wheel).

## Anything you could not verify

* **CPU index install command**: `pip install torch --index-url https://download.pytorch.org/whl/cpu` was blocked by the sandbox proxy, so it was not executed here. The default PyPI wheel was used.
* **GPU/CUDA**: everything was run on CPU only. The CUDA paths (`Trainer`/`Evaluator` default device) were not exercised.
* **Python 3.9 compatibility**: tests ran on Python 3.13 only. The code keeps `typing.Optional`/`List` and avoids 3.10+ syntax, but this was not executed on 3.9.
* **Mermaid rendering**: the diagram syntax was written to GitHub's mermaid dialect but not rendered in a browser.
