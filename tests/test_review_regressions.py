import numpy as np
import torch
import torch.nn.functional as F

from transformer import GPT, TransformerConfig
from transformer.attention.multi_head_attention import MultiHeadAttention
from transformer.tokenizer import BPETokenizer
from transformer.training import Loss


def test_loss_all_padding_targets_is_zero_not_nan():
    loss_fn = Loss(pad_token_id=0, label_smoothing=0.1)
    logits = torch.randn(2, 5, 30, requires_grad=True)
    loss = loss_fn(logits, torch.zeros(2, 5, dtype=torch.long))
    assert loss.item() == 0.0
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_loss_ignores_padding_positions():
    logits = torch.randn(2, 5, 30)
    targets = torch.randint(1, 30, (2, 5))
    targets[0, 3:] = 0
    mask = targets != 0
    expected = F.cross_entropy(logits[mask], targets[mask])
    assert torch.allclose(Loss(0)(logits, targets), expected, atol=1e-6)


def test_bpe_decode_accepts_numpy_integers():
    tok = BPETokenizer().train(["hello world hello there"] * 3, vocab_size=280)
    ids = tok.encode("hello world", add_special_tokens=False)
    assert tok.decode(list(np.array(ids))) == "hello world"
    assert tok.decode(ids) == "hello world"


def test_gqa_consecutive_query_heads_share_kv_head():
    torch.manual_seed(0)
    mha = MultiHeadAttention(32, 8, n_kv_heads=2)
    x = torch.randn(2, 6, 32)
    out, _ = mha(x, x, x)
    b, t, h, kh, d = 2, 6, 8, 2, 4
    q = mha.w_q(x).view(b, t, h, d).transpose(1, 2)
    k = mha.w_k(x).view(b, t, kh, d).transpose(1, 2)[:, torch.arange(h) // (h // kh)]
    v = mha.w_v(x).view(b, t, kh, d).transpose(1, 2)[:, torch.arange(h) // (h // kh)]
    ref = mha.w_o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, h * d))
    assert torch.allclose(out, ref, atol=1e-5)


def test_generation_to_max_seq_len_boundary_mqa_rotary_cache_equals_nocache():
    from transformer.generation import Generator, Sampler

    torch.manual_seed(0)
    cfg = TransformerConfig(
        vocab_size=40, d_model=32, n_layers=2, n_heads=4, n_kv_heads=1, d_ff=64,
        max_seq_len=16, dropout=0.0, position_encoding="rotary", tie_embeddings=True,
    )
    model = GPT(cfg)
    gen = Generator(model, Sampler(temperature=0))
    prompt = torch.randint(1, 40, (2, 1))
    a = gen.generate(prompt, max_new_tokens=15, use_cache=True)
    b = gen.generate(prompt, max_new_tokens=15, use_cache=False)
    assert a.shape == (2, 16)
    assert torch.equal(a, b)
