import pytest
import torch

from transformer import Transformer, TransformerConfig
from transformer.attention import CrossAttention
from transformer.generation import CrossAttentionCache, Generator, KVCache, Sampler

VARIANTS = {
    "classic": dict(),
    "modern": dict(position_encoding="rotary", norm_type="rmsnorm", activation="swiglu"),
    "gqa": dict(n_kv_heads=2),
    "tied": dict(tie_embeddings=True),
}


def cfg(**overrides) -> TransformerConfig:
    base = dict(vocab_size=50, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=32, dropout=0.0)
    base.update(overrides)
    return TransformerConfig(**base)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def make_src():
    src = torch.randint(3, 50, (2, 6))
    src[1, 4:] = 0  # right-padded row
    return src


def count_cross_kv_calls(model):
    counts = {"n": 0}
    handles = []
    for module in model.modules():
        if isinstance(module, CrossAttention):
            for proj in (module.w_k, module.w_v):
                handles.append(proj.register_forward_pre_hook(lambda m, args: counts.__setitem__("n", counts["n"] + 1)))
    return counts, handles


@pytest.mark.parametrize("variant", VARIANTS)
def test_cached_decode_matches_uncached(variant):
    config = cfg(**VARIANTS[variant])
    model = Transformer(config).eval()
    src = make_src()
    tgt = torch.randint(1, 50, (2, 7))
    mask = model.make_pad_mask(src)
    with torch.no_grad():
        memory = model.encode(src, mask)
        full = model.decode(tgt, memory, memory_mask=mask)

        # Full decode filling the cross caches.
        caches = [CrossAttentionCache() for _ in range(config.n_decoder_layers)]
        cached_full = model.decode(tgt, memory, memory_mask=mask, cross_kv_caches=caches)
        assert torch.allclose(cached_full, full, atol=1e-5)
        assert all(c.is_filled for c in caches)

        # Incremental decode: self-attention KV cache + cross cache; memory is ignored once filled.
        kv = [KVCache(2, config.n_kv_heads, 16, config.head_dim) for _ in range(config.n_decoder_layers)]
        cross = [CrossAttentionCache() for _ in range(config.n_decoder_layers)]
        steps = [model.decode(tgt[:, :3], memory, memory_mask=mask, kv_caches=kv, start_pos=0, cross_kv_caches=cross)]
        for t in range(3, 7):
            steps.append(
                model.decode(
                    tgt[:, t : t + 1], None, memory_mask=mask, kv_caches=kv, start_pos=t, cross_kv_caches=cross
                )
            )
        assert torch.allclose(torch.cat(steps, dim=1), full, atol=1e-5)


@pytest.mark.parametrize("variant", VARIANTS)
def test_greedy_generation_with_and_without_cache_identical(variant):
    model = Transformer(cfg(**VARIANTS[variant]))
    generator = Generator(model, sampler=Sampler(temperature=0), bos_token_id=1)
    src = make_src()
    with_cache = generator.generate(src, max_new_tokens=8, use_cache=True)
    without_cache = generator.generate(src, max_new_tokens=8, use_cache=False)
    assert with_cache.shape == (2, 9)
    assert torch.equal(with_cache, without_cache)

    # The padded row must behave as if it were not padded at all (memory mask respected).
    unpadded = generator.generate(src[1:2, :4], max_new_tokens=8, use_cache=True)
    assert torch.equal(with_cache[1:2], unpadded)


@pytest.mark.parametrize("variant", ["classic", "gqa"])
def test_cross_kv_projected_once_per_layer_per_generate(variant):
    config = cfg(**VARIANTS[variant])
    model = Transformer(config)
    generator = Generator(model, sampler=Sampler(temperature=0), bos_token_id=1)
    src = make_src()
    steps = 6

    counts, handles = count_cross_kv_calls(model)
    generator.generate(src, max_new_tokens=steps, use_cache=True)
    assert counts["n"] == 2 * config.n_decoder_layers  # w_k and w_v, once per layer

    counts["n"] = 0
    generator.generate(src, max_new_tokens=steps, use_cache=True)
    assert counts["n"] == 2 * config.n_decoder_layers  # fresh caches per generate(), still once

    counts["n"] = 0
    generator.generate(src, max_new_tokens=steps, use_cache=False)
    assert counts["n"] == 2 * config.n_decoder_layers * steps
    for h in handles:
        h.remove()


def test_cross_attention_cache_class():
    cache = CrossAttentionCache()
    assert not cache.is_filled
    k1, v1 = torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4)
    k2, v2 = torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4)

    out_k, out_v = cache.update(k1, v1)
    assert out_k is k1 and out_v is v1 and cache.is_filled

    out_k, out_v = cache.update(k2, v2)  # later calls do not append or overwrite
    assert out_k is k1 and out_v is v1
    assert out_k.shape == (1, 2, 3, 4)

    cache.reset()
    assert not cache.is_filled and cache.k is None and cache.v is None
    out_k, _ = cache.update(k2, v2)
    assert out_k is k2


def test_cross_attention_module_skips_projection_when_filled():
    attn = CrossAttention(d_model=32, n_heads=4, n_kv_heads=2).eval()
    x, memory = torch.randn(2, 3, 32), torch.randn(2, 5, 32)
    mask = torch.ones(2, 1, 1, 5, dtype=torch.bool)
    mask[1, ..., 3:] = False
    reference, _ = attn(x, memory, mask=mask)

    cache = CrossAttentionCache()
    first, _ = attn(x, memory, mask=mask, cross_cache=cache)
    second, _ = attn(x, None, mask=mask, cross_cache=cache)
    assert torch.allclose(first, reference) and torch.allclose(second, reference)

    with pytest.raises(ValueError):
        attn(x, None, cross_cache=CrossAttentionCache())


def test_no_cache_still_works_as_before():
    model = Transformer(cfg()).eval()
    src, tgt = make_src(), torch.randint(1, 50, (2, 5))
    with torch.no_grad():
        logits = model(src, tgt)
        mask = model.make_pad_mask(src)
        memory = model.encode(src, mask)
        explicit = model.decode(tgt, memory, tgt_mask=model.make_pad_mask(tgt), memory_mask=mask, cross_kv_caches=None)
    assert logits.shape == (2, 5, 50)
    assert torch.allclose(logits, explicit, atol=1e-6)
