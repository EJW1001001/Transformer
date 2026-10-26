"""Mathematical-correctness tests for attention, positional encodings and the BPE tokenizer.

These compare the from-scratch implementations against closed-form formulas or PyTorch
reference ops, and check equivalences that must hold exactly (GQA vs MHA, cached vs
uncached decoding).
"""

import math
import random

import pytest
import torch
import torch.nn.functional as F

from transformer import GPT, TransformerConfig
from transformer.attention import (
    CausalSelfAttention,
    CrossAttention,
    GroupedQueryAttention,
    MultiHeadAttention,
    ScaledDotProductAttention,
    SelfAttention,
)
from transformer.embeddings import PositionalEncoding, RotaryPositionalEmbedding
from transformer.generation import KVCache
from transformer.tokenizer import BPETokenizer


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


# --------------------------------------------------------------------------- attention core


def test_sdpa_matches_closed_form_with_sqrt_dk_scaling():
    q, k, v = torch.randn(3, 2, 4, 5, 16).unbind(0)
    out, weights = ScaledDotProductAttention()(q, k, v)

    expected_weights = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(16), dim=-1)
    assert torch.allclose(weights, expected_weights, atol=1e-6)
    assert torch.allclose(out, expected_weights @ v, atol=1e-6)
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v), atol=1e-6)


def test_sdpa_mask_zeroes_masked_weights_and_matches_torch():
    q, k, v = torch.randn(3, 2, 4, 5, 8).unbind(0)
    mask = torch.rand(2, 1, 5, 5) > 0.4
    mask[..., 0] = True  # keep every row at least partially visible
    out, weights = ScaledDotProductAttention()(q, k, v, mask)

    assert torch.all(weights.masked_select(~mask.expand_as(weights)) == 0)
    assert torch.allclose(weights.sum(-1), torch.ones(2, 4, 5), atol=1e-6)
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v, attn_mask=mask), atol=1e-6)


def test_sdpa_fully_masked_row_is_finite():
    q, k, v = torch.randn(3, 1, 1, 3, 4).unbind(0)
    mask = torch.ones(1, 1, 3, 3, dtype=torch.bool)
    mask[..., 1, :] = False
    out, weights = ScaledDotProductAttention()(q, k, v, mask)
    assert torch.isfinite(out).all()
    assert torch.allclose(weights[0, 0, 1], torch.full((3,), 1 / 3))  # uniform, not NaN


def test_causal_mask_shape_and_triangularity():
    mask = CausalSelfAttention.causal_mask(5)
    assert mask.shape == (1, 1, 5, 5)
    assert torch.equal(mask[0, 0], torch.tril(torch.ones(5, 5)))


def test_causal_self_attention_weights_are_lower_triangular():
    attn = CausalSelfAttention(d_model=16, n_heads=4).eval()
    _, weights = attn(torch.randn(2, 6, 16))
    assert weights.shape == (2, 4, 6, 6)
    upper = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)
    assert torch.all(weights[..., upper] == 0)


@pytest.mark.parametrize("n_kv_heads", [1, 2, 4])
def test_attention_module_output_shapes(n_kv_heads):
    x, mem = torch.randn(2, 5, 32), torch.randn(2, 7, 32)
    out, w = SelfAttention(32, 4, n_kv_heads=n_kv_heads)(x)
    assert out.shape == (2, 5, 32) and w.shape == (2, 4, 5, 5)
    out, w = CrossAttention(32, 4, n_kv_heads=n_kv_heads)(x, mem)
    assert out.shape == (2, 5, 32) and w.shape == (2, 4, 5, 7)


# --------------------------------------------------------------------------- GQA


def test_mha_with_n_kv_heads_equal_n_heads_is_plain_mha():
    mha = MultiHeadAttention(32, 4).eval()
    explicit = MultiHeadAttention(32, 4, n_kv_heads=4).eval()
    explicit.load_state_dict(mha.state_dict())
    x = torch.randn(2, 6, 32)
    assert explicit.n_rep == 1
    assert torch.equal(mha(x, x, x)[0], explicit(x, x, x)[0])


def test_gqa_equals_mha_with_replicated_kv_weights():
    """GQA with n_kv_heads=2 must equal an MHA whose K/V heads are copies of the grouped ones."""
    d_model, n_heads, n_kv, head_dim = 32, 8, 2, 4
    gqa = GroupedQueryAttention(d_model, n_heads, n_kv).eval()
    mha = MultiHeadAttention(d_model, n_heads).eval()

    group = n_heads // n_kv  # query head h uses kv head h // group
    with torch.no_grad():
        for name in ("w_q", "w_o"):
            getattr(mha, name).load_state_dict(getattr(gqa, name).state_dict())
        for name in ("w_k", "w_v"):
            src, dst = getattr(gqa, name), getattr(mha, name)
            w = src.weight.view(n_kv, head_dim, d_model).repeat_interleave(group, dim=0)
            b = src.bias.view(n_kv, head_dim).repeat_interleave(group, dim=0)
            dst.weight.copy_(w.reshape(n_heads * head_dim, d_model))
            dst.bias.copy_(b.reshape(-1))

    x = torch.randn(2, 5, d_model)
    out_gqa, w_gqa = gqa(x, x, x)
    out_mha, w_mha = mha(x, x, x)
    assert torch.allclose(out_gqa, out_mha, atol=1e-6)
    assert torch.allclose(w_gqa, w_mha, atol=1e-6)


def test_repeat_kv_groups_consecutive_query_heads():
    kv = torch.arange(2).view(1, 2, 1, 1).float()
    rep = MultiHeadAttention._repeat_kv(kv, 3)
    assert rep.flatten().tolist() == [0, 0, 0, 1, 1, 1]


# --------------------------------------------------------------------------- KV cache


@pytest.mark.parametrize("use_rotary", [False, True])
@pytest.mark.parametrize("n_kv_heads", [4, 2, 1])
def test_causal_attention_cached_equals_uncached(use_rotary, n_kv_heads):
    attn = CausalSelfAttention(32, 4, n_kv_heads=n_kv_heads, use_rotary=use_rotary, max_seq_len=16).eval()
    x = torch.randn(2, 7, 32)
    full, _ = attn(x)

    cache = KVCache(2, n_kv_heads, 16, 8)
    chunks = [attn(x[:, :3], kv_cache=cache, start_pos=0)[0]]
    for t in range(3, 7):
        chunks.append(attn(x[:, t : t + 1], kv_cache=cache, start_pos=t)[0])
    assert cache.seq_len == 7
    assert torch.allclose(torch.cat(chunks, dim=1), full, atol=1e-5)


def test_gpt_sinusoidal_cache_one_token_at_a_time_matches_full():
    config = TransformerConfig(vocab_size=30, d_model=24, n_layers=2, n_heads=3, d_ff=48, max_seq_len=12, dropout=0.0)
    model = GPT(config).eval()
    ids = torch.randint(1, 30, (1, 10))
    caches = [KVCache(1, config.n_kv_heads, 12, config.head_dim) for _ in range(config.n_decoder_layers)]
    with torch.no_grad():
        full = model(ids)
        steps = torch.cat([model(ids[:, t : t + 1], kv_caches=caches, start_pos=t) for t in range(10)], dim=1)
    assert torch.allclose(steps, full, atol=1e-5)


# --------------------------------------------------------------------------- positional encodings


@pytest.mark.parametrize("d_model", [8, 7])
def test_sinusoidal_encoding_matches_formula(d_model):
    pe = PositionalEncoding(d_model, max_seq_len=20).pe[0]
    assert pe.shape == (20, d_model)
    for pos in (0, 1, 13):
        for i in range(d_model):
            angle = pos / 10000 ** (2 * (i // 2) / d_model)
            expected = math.sin(angle) if i % 2 == 0 else math.cos(angle)
            assert pe[pos, i].item() == pytest.approx(expected, abs=1e-5)


def test_odd_d_model_model_builds_and_runs():
    # Regression: PositionalEncoding used to crash for odd d_model.
    config = TransformerConfig(vocab_size=20, d_model=9, n_heads=3, n_layers=1, d_ff=16, max_seq_len=8)
    assert GPT(config)(torch.randint(1, 20, (2, 5))).shape == (2, 5, 20)


def test_sinusoidal_start_pos_offsets_positions():
    pe = PositionalEncoding(16, max_seq_len=10)
    x = torch.zeros(1, 3, 16)
    assert torch.equal(pe(x, start_pos=4), pe.pe[:, 4:7])


def test_rotary_preserves_norm_and_is_identity_at_position_zero():
    rope = RotaryPositionalEmbedding(head_dim=8, max_seq_len=16)
    x = torch.randn(2, 3, 6, 8)
    cos, sin = rope(6)
    rotated = RotaryPositionalEmbedding.apply_rotary(x, cos, sin)
    assert torch.allclose(rotated.norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    assert torch.allclose(rotated[:, :, 0], x[:, :, 0])


def test_rotary_cache_grows_beyond_max_seq_len():
    rope = RotaryPositionalEmbedding(head_dim=4, max_seq_len=4)
    cos, _ = rope(10)
    assert cos.shape == (10, 4)


# --------------------------------------------------------------------------- tokenizer


def test_bpe_roundtrip_random_unicode():
    rng = random.Random(0)
    alphabet = "abcde fgh  \n\t.,!?'0123456789éß你好\U0001f600"
    tok = BPETokenizer().train(["".join(rng.choice(alphabet) for _ in range(300)) for _ in range(5)], vocab_size=320)
    for _ in range(50):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        assert tok.decode(tok.encode(text)) == text
        assert tok.decode(tok.encode(text, add_special_tokens=False)) == text
