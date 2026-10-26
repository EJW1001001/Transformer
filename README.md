# Transformer from scratch (PyTorch)

A readable, tested implementation of the Transformer family written from first principles in
PyTorch. It has no `nn.MultiheadAttention`, no `nn.TransformerEncoder` and no HuggingFace code.
One config builds either the original 2017 encoder-decoder (sinusoidal positions, LayerNorm,
GELU) or a modern LLaMA-style decoder (RoPE, RMSNorm, SwiGLU, grouped-query attention). Around
that core sit a byte-level BPE tokenizer, KV-cached generation, a training loop and evaluation
metrics. A test-suite of about 130 tests checks the maths against closed-form formulas and
PyTorch reference ops.

## What is implemented

| Area | Components (all in `transformer/`) |
|---|---|
| Attention | Scaled dot-product (`softmax(QKᵀ/√d_k)V`, masks applied before the softmax), multi-head, **grouped-query / multi-query** (`n_kv_heads < n_heads`), self-, causal self- and cross-attention |
| Positions | Sinusoidal encoding, **rotary embeddings (RoPE)** applied to Q/K inside self-attention |
| Blocks | Pre-norm encoder and decoder blocks; **LayerNorm** and **RMSNorm** written by hand; GELU/ReLU MLP and **SwiGLU** |
| Models | `EncoderOnlyModel` (BERT-style body), `DecoderOnlyModel` + `GPT` (LM head), `EncoderDecoderModel` + `Transformer` (seq2seq with automatic padding masks); optional weight tying; GPT-2 style init |
| Inference | `Generator` for both GPT and seq2seq: greedy, temperature, top-k and top-p sampling (`Sampler`); **KV cache** for self-attention and a **cross-attention cache**, so the encoder memory is projected only once per `generate()` call; early stop on EOS |
| Tokenizers | **Byte-level BPE** (GPT-2 regex pre-tokenization, incremental pair counts, deterministic, exact round-trip, never emits `<unk>`), plus a simple word-level tokenizer |
| Training | Padding-aware cross-entropy with label smoothing; AdamW with no decay on biases and norms; linear warmup and cosine LR schedule; `Trainer` with gradient clipping, validation and checkpointing; `Evaluator` reporting token-weighted loss, perplexity and accuracy |

**Tech stack:** Python ≥ 3.9 and PyTorch ≥ 2.0. The library needs nothing else, and the tokenizer uses only the standard library. Tests use pytest and linting uses ruff.

## Architecture

The diagram shows the seq2seq `Transformer`. `GPT` uses the same decoder stack without the
cross-attention sub-layer (`Decoder(use_cross_attention=False)`). `EncoderOnlyModel` is the left column alone.

```mermaid
flowchart TB
    subgraph ENC["Encoder: embedding, then EncoderBlock x n_layers"]
        direction TB
        E_in["src_ids (B, S)"] --> E_emb["TokenEmbedding · √d_model<br/>+ PositionalEncoding (sinusoidal)"]
        E_emb --> E_n1["Norm1"] --> E_sa["SelfAttention<br/>(MHA/GQA, RoPE if rotary)<br/>src padding mask"]
        E_sa --> E_r1(("+"))
        E_emb --> E_r1
        E_r1 --> E_n2["Norm2"] --> E_ff["FFN<br/>GELU/ReLU MLP or SwiGLU"] --> E_r2(("+"))
        E_r1 --> E_r2
        E_r2 --> E_fn["final Norm"]
    end

    subgraph DEC["Decoder: embedding, then DecoderBlock x n_decoder_layers"]
        direction TB
        D_in["tgt_ids (B, T)"] --> D_emb["TokenEmbedding · √d_model<br/>+ PositionalEncoding (start_pos)"]
        D_emb --> D_n1["Norm1"] --> D_sa["CausalSelfAttention<br/>causal ⊙ tgt padding mask<br/>KVCache"]
        D_sa --> D_r1(("+"))
        D_emb --> D_r1
        D_r1 --> D_n2["Norm2"] --> D_ca["CrossAttention<br/>Q from decoder, K/V from memory<br/>CrossAttentionCache"]
        D_ca --> D_r2(("+"))
        D_r1 --> D_r2
        D_r2 --> D_n3["Norm3"] --> D_ff["FFN"] --> D_r3(("+"))
        D_r2 --> D_r3
        D_r3 --> D_fn["final Norm"] --> HEAD["LMHead (optionally tied)<br/>logits (B, T, vocab)"]
    end

    E_fn -- "memory (B, S, d_model)" --> D_ca
```

Inside every attention module (`MultiHeadAttention`):

```mermaid
flowchart LR
    X["query / key / value inputs"] --> P["W_q → n_heads<br/>W_k, W_v → n_kv_heads"]
    P --> R["RoPE on Q,K<br/>(self-attn only)"]
    R --> C["KVCache.update<br/>(stores n_kv_heads, post-RoPE)"]
    C --> G["repeat K/V × n_heads/n_kv_heads<br/>(GQA grouping)"]
    G --> S["ScaledDotProductAttention<br/>QKᵀ/√d_k → mask → softmax → ·V"]
    S --> O["concat heads → W_o"]
```

Two design decisions:

* All blocks are **pre-norm** (`x + Sublayer(Norm(x))`), as in GPT-2 and LLaMA, and each stack ends with a final norm. This differs from the post-norm layout in Vaswani et al.
* Masked scores are filled with `finfo.min` instead of `-inf`. The softmax result is the same, but a fully padded row gives uniform weights instead of `NaN`.

### Project structure

```
transformer/
├── config/          TransformerConfig dataclass (all hyper-parameters + validation)
├── attention/       ScaledDotProduct, MultiHead (+GQA), GroupedQuery, Self, CausalSelf, Cross
├── embeddings/      TokenEmbedding, sinusoidal PositionalEncoding, RotaryPositionalEmbedding
├── normalization/   LayerNorm, RMSNorm (+ factory)
├── feed_forward/    FeedForward (GELU/ReLU), SwiGLU (+ factory)
├── encoder/         EncoderBlock, Encoder
├── decoder/         DecoderBlock, Decoder
├── models/          EncoderOnlyModel, DecoderOnlyModel, EncoderDecoderModel, GPT, init utils
├── transformer/     Transformer = EncoderDecoderModel + LMHead + automatic padding masks
├── output/          LMHead
├── generation/      KVCache, CrossAttentionCache, Sampler, Generator
├── tokenizer/       Vocabulary, word-level Tokenizer, byte-level BPETokenizer
├── training/        Loss, Optimizer (AdamW + schedule), Trainer, batch dispatch
└── evaluation/      Evaluator, Metrics
examples/            quickstart.py, train_gpt.py, train_seq2seq.py
tests/               pytest suite (shapes, maths, caching equivalence, tokenizer, training)
```

## Setup

Prerequisites: Python 3.9+ and pip. No environment variables or API keys are needed.

```bash
git clone <this repo> && cd Transformer
python -m venv .venv && source .venv/bin/activate

# Optional: the CPU-only PyTorch wheel is much smaller than the default CUDA build
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -e ".[dev]"     # library + pytest, numpy (one test), ruff
```

## Quickstart

```python
import torch

from transformer import GPT, Transformer, TransformerConfig
from transformer.generation import Generator, Sampler
from transformer.tokenizer import BPETokenizer

# 1. Byte-level BPE tokenizer: exact round-trip for any Unicode text
tok = BPETokenizer().train(["the cat sat on the mat", "the dog sat on the rug"] * 50, vocab_size=300)
ids = tok.encode("the cat sat")                  # [<bos>, ..., <eos>]
assert tok.decode(ids) == "the cat sat"

# 2. A LLaMA-style GPT: RoPE + RMSNorm + SwiGLU + grouped-query attention
config = TransformerConfig(
    vocab_size=len(tok), d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128,
    max_seq_len=64, position_encoding="rotary", norm_type="rmsnorm", activation="swiglu",
)
gpt = GPT(config)
logits = gpt(torch.tensor([ids]))                # (batch=1, seq, vocab_size)
print(logits.shape)

# 3. Greedy generation with a KV cache (identical output to the uncached path)
gen = Generator(gpt, sampler=Sampler(temperature=0), eos_token_id=tok.vocabulary.eos_id)
prompt = torch.tensor([ids[:-1]])                # drop <eos>
assert torch.equal(gen.generate(prompt, 10, use_cache=True), gen.generate(prompt, 10, use_cache=False))

# 4. The original encoder-decoder Transformer (sinusoidal PE, LayerNorm, GELU)
seq2seq = Transformer(TransformerConfig(vocab_size=len(tok), d_model=64, n_layers=2, n_heads=4, d_ff=128))
src, tgt = torch.randint(4, len(tok), (2, 7)), torch.randint(4, len(tok), (2, 5))
print(seq2seq(src, tgt).shape)                   # (2, 5, vocab_size); padding masks built automatically
```

## Running the examples

All examples run on CPU in seconds.

| Command | What it does | Default runtime* |
|---|---|---|
| `python examples/quickstart.py` | Forward pass and sampling with random weights for GPT and seq2seq | ~1 s |
| `python examples/train_gpt.py` | Trains a tiny GPT on a toy corpus, then generates *"the cat sat on the mat ."* | ~7 s |
| `python examples/train_seq2seq.py` | Trains a seq2seq model to reverse symbol sequences, reaching 100% val accuracy | ~15 s |

\*Wall-clock time on the CPU-only machine used for this review, with PyTorch 2.14.

Both training scripts accept size flags (`--help`). The defaults reproduce the results above.
For a smoke test:

```bash
python examples/train_gpt.py --epochs 1 --d-model 32 --n-heads 2 --d-ff 64 --repeat 2
python examples/train_seq2seq.py --epochs 1 --steps-per-epoch 5 --batch-size 8 --d-model 32
```

## Testing

```bash
pytest                # ~130 tests, ~5 s on CPU
ruff check .          # lint (config in pyproject.toml)
```

What the tests check, besides shapes:

* **Attention maths:** outputs and weights match `softmax(QKᵀ/√d_k)V` and `torch.nn.functional.scaled_dot_product_attention`, including masks. Masked weights are exactly 0, fully masked rows stay finite, and causal weights are lower-triangular.
* **GQA:** `n_kv_heads == n_heads` gives plain MHA. GQA equals an MHA whose K/V weights are the grouped heads replicated. Consecutive query heads share a K/V head.
* **Caching:** cached and uncached outputs are equal for causal attention, GPT and seq2seq. This holds with and without RoPE, for MHA, GQA and MQA, and for prompt-then-step and token-by-token decoding. Greedy generation is identical with and without the cache, and cross-attention K/V are projected exactly once per layer.
* **Causality and padding:** changing future tokens never changes past logits, and padding the source never changes outputs.
* **Positional encodings:** the sinusoidal table matches the paper's formula, including for odd `d_model`. RoPE preserves norms and scores depend only on relative position.
* **Tokenizer:** exact BPE round-trip on randomized Unicode, emoji, CJK, whitespace and control characters. Also determinism, save/load, truncation and special tokens.
* **Training:** loss decreases, checkpoints round-trip, the LR schedule values are correct, and padding is ignored by the loss.
* **Examples:** every script runs end-to-end with tiny settings.

## Known limitations and roadmap

* `Generator` does not take an attention mask for decoder-only models, so **batched prompts must have equal length** (no left-padding support yet).
* Attention is the explicit O(n²) kernel so that weights can be returned. There is no FlashAttention or `F.scaled_dot_product_attention` fast path.
* Sinusoidal positions apply only up to `max_seq_len`. RoPE tables grow on demand, but generation is still capped at `max_seq_len`.
* There is no mixed-precision or distributed training, and no beam search.
* The encoder-decoder shares one vocabulary between source and target.

Possible next steps: an optional `F.scaled_dot_product_attention` fast path, left-padding and
attention masks in `Generator`, beam search, and AMP in `Trainer`.
