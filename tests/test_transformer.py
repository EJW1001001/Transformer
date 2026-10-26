import math

import pytest
import torch
import torch.nn as nn

from transformer import GPT, EncoderDecoderModel, EncoderOnlyModel, Transformer, TransformerConfig
from transformer.attention import GroupedQueryAttention
from transformer.embeddings import RotaryPositionalEmbedding
from transformer.evaluation import Evaluator, Metrics
from transformer.generation import Generator, KVCache, Sampler
from transformer.normalization import LayerNorm, RMSNorm
from transformer.tokenizer import Tokenizer
from transformer.training import Loss, Optimizer, Trainer

VARIANTS = {
    "classic": dict(),
    "modern": dict(position_encoding="rotary", norm_type="rmsnorm", activation="swiglu"),
    "gqa_rotary": dict(position_encoding="rotary", n_kv_heads=2),
    "no_position": dict(position_encoding="none"),
    "tied": dict(tie_embeddings=True),
}


def cfg(**overrides) -> TransformerConfig:
    base = dict(vocab_size=50, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=32, dropout=0.0)
    base.update(overrides)
    return TransformerConfig(**base)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


@pytest.mark.parametrize("variant", VARIANTS)
def test_gpt_shape_and_causality(variant):
    model = GPT(cfg(**VARIANTS[variant])).eval()
    ids = torch.randint(1, 50, (2, 10))
    logits = model(ids)
    assert logits.shape == (2, 10, 50)

    changed = ids.clone()
    changed[:, 6:] = torch.randint(1, 50, (2, 4))
    assert torch.allclose(model(changed)[:, :6], logits[:, :6], atol=1e-5)


@pytest.mark.parametrize("variant", VARIANTS)
def test_gpt_kv_cache_matches_full_forward(variant):
    config = cfg(**VARIANTS[variant])
    model = GPT(config).eval()
    ids = torch.randint(1, 50, (2, 9))
    full = model(ids)

    caches = [KVCache(2, config.n_kv_heads, 16, config.head_dim) for _ in range(config.n_decoder_layers)]
    steps = [model(ids[:, :4], kv_caches=caches, start_pos=0)]
    for t in range(4, 9):
        steps.append(model(ids[:, t : t + 1], kv_caches=caches, start_pos=t))
    assert torch.allclose(torch.cat(steps, dim=1), full, atol=1e-5)


@pytest.mark.parametrize("variant", VARIANTS)
def test_encoder_only_padding_invariance(variant):
    model = EncoderOnlyModel(cfg(**VARIANTS[variant])).eval()
    ids = torch.randint(1, 50, (2, 5))
    padded = torch.cat([ids, torch.zeros(2, 3, dtype=torch.long)], dim=1)
    mask = torch.cat([torch.ones(2, 5), torch.zeros(2, 3)], dim=1)

    out = model(ids)
    out_padded = model(padded, attention_mask=mask)
    assert out.shape == (2, 5, 32)
    assert torch.allclose(out, out_padded[:, :5], atol=1e-5)


@pytest.mark.parametrize("variant", VARIANTS)
def test_seq2seq_padding_invariance_and_causality(variant):
    model = Transformer(cfg(**VARIANTS[variant])).eval()
    src = torch.randint(1, 50, (2, 6))
    tgt = torch.randint(1, 50, (2, 7))
    logits = model(src, tgt)
    assert logits.shape == (2, 7, 50)

    padded_src = torch.cat([src, torch.zeros(2, 4, dtype=torch.long)], dim=1)
    assert torch.allclose(model(padded_src, tgt), logits, atol=1e-5)

    changed = tgt.clone()
    changed[:, 4:] = torch.randint(1, 50, (2, 3))
    assert torch.allclose(model(src, changed)[:, :4], logits[:, :4], atol=1e-5)


def test_fully_padded_source_does_not_produce_nan():
    model = Transformer(cfg()).eval()
    src = torch.zeros(1, 4, dtype=torch.long)
    tgt = torch.randint(1, 50, (1, 3))
    assert torch.isfinite(model(src, tgt)).all()


def test_tie_embeddings_share_weights():
    gpt = GPT(cfg(tie_embeddings=True))
    assert gpt.lm_head.linear.weight is gpt.model.token_embedding.embedding.weight

    t = Transformer(cfg(tie_embeddings=True))
    assert t.model.src_embedding is t.model.tgt_embedding
    assert t.lm_head.linear.weight is t.model.tgt_embedding.embedding.weight


def test_embedding_padding_row_is_zero():
    gpt = GPT(cfg())
    assert gpt.model.token_embedding.embedding.weight[0].abs().sum() == 0


@pytest.mark.parametrize("variant", ["classic", "modern", "gqa_rotary"])
def test_gpt_greedy_generation_cache_matches_no_cache(variant):
    model = GPT(cfg(**VARIANTS[variant]))
    generator = Generator(model, sampler=Sampler(temperature=0))
    prompt = torch.randint(1, 50, (2, 5))
    with_cache = generator.generate(prompt, max_new_tokens=8, use_cache=True)
    without_cache = generator.generate(prompt, max_new_tokens=8, use_cache=False)
    assert with_cache.shape == (2, 13)
    assert torch.equal(with_cache, without_cache)


@pytest.mark.parametrize("variant", ["classic", "modern", "tied"])
def test_seq2seq_greedy_generation_cache_matches_no_cache(variant):
    model = Transformer(cfg(**VARIANTS[variant]))
    generator = Generator(model, sampler=Sampler(temperature=0), bos_token_id=1)
    src = torch.randint(3, 50, (2, 6))
    src[1, 4:] = 0
    with_cache = generator.generate(src, max_new_tokens=8, use_cache=True)
    without_cache = generator.generate(src, max_new_tokens=8, use_cache=False)
    assert with_cache.shape == (2, 9)
    assert (with_cache[:, 0] == 1).all()
    assert torch.equal(with_cache, without_cache)


def test_seq2seq_generation_requires_bos():
    generator = Generator(Transformer(cfg()))
    with pytest.raises(ValueError):
        generator.generate(torch.randint(1, 50, (1, 4)))


def test_generation_stops_at_eos_and_pads_finished_rows():
    model = GPT(cfg())
    prompt = torch.randint(1, 50, (2, 4))
    greedy = Sampler(temperature=0)

    first = Generator(model, sampler=greedy).generate(prompt, max_new_tokens=1)[:, -1]
    eos = first[0].item()
    out = Generator(model, sampler=greedy, eos_token_id=eos, pad_token_id=0).generate(prompt, max_new_tokens=6)

    assert out[0, 4].item() == eos
    assert (out[0, 5:] == 0).all()
    if first[1].item() != eos:
        assert out.size(1) > 5 or (out[1, 4:] != eos).all()


def test_generation_rejects_too_long_requests():
    model = GPT(cfg(max_seq_len=16))
    with pytest.raises(ValueError):
        Generator(model).generate(torch.randint(1, 50, (1, 10)), max_new_tokens=10)


def test_generator_restores_training_mode():
    model = GPT(cfg()).train()
    Generator(model).generate(torch.randint(1, 50, (1, 3)), max_new_tokens=2)
    assert model.training


def test_sampler_modes():
    logits = torch.tensor([[0.1, 5.0, 0.2, 4.0]])
    assert Sampler(temperature=0)(logits).item() == 1
    assert all(Sampler(top_k=1)(logits).item() == 1 for _ in range(20))
    assert all(Sampler(top_p=0.5)(logits).item() == 1 for _ in range(20))
    assert {Sampler(top_k=2)(logits).item() for _ in range(200)} <= {1, 3}
    with pytest.raises(ValueError):
        Sampler(top_p=0.0)


def test_kv_cache_overflow():
    cache = KVCache(1, 2, 4, 8)
    cache.update(torch.zeros(1, 2, 3, 8), torch.zeros(1, 2, 3, 8))
    with pytest.raises(ValueError):
        cache.update(torch.zeros(1, 2, 2, 8), torch.zeros(1, 2, 2, 8))


def test_grouped_query_attention():
    gqa = GroupedQueryAttention(d_model=32, n_heads=4, n_kv_heads=2)
    assert gqa.w_k.out_features == 2 * 8
    out, weights = gqa(*(torch.randn(2, 5, 32),) * 3)
    assert out.shape == (2, 5, 32) and weights.shape == (2, 4, 5, 5)
    with pytest.raises(ValueError):
        GroupedQueryAttention(d_model=32, n_heads=4, n_kv_heads=4)


def test_rotary_scores_depend_only_on_relative_position():
    rope = RotaryPositionalEmbedding(head_dim=16, max_seq_len=16)
    x = torch.randn(1, 1, 1, 16).expand(1, 1, 8, 16)
    cos, sin = rope(8)
    rotated = RotaryPositionalEmbedding.apply_rotary(x, cos, sin)
    scores = rotated[0, 0] @ rotated[0, 0].T
    assert torch.allclose(scores[0, 2], scores[3, 5], atol=1e-5)
    assert torch.allclose(scores[1, 4], scores[2, 5], atol=1e-5)


def test_norms_match_reference():
    x = torch.randn(3, 7, 16)
    ln = LayerNorm(16)
    assert torch.allclose(ln(x), nn.LayerNorm(16, eps=1e-5)(x), atol=1e-5)

    rms = RMSNorm(16, eps=1e-6)
    expected = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    assert torch.allclose(rms(x), expected, atol=1e-5)


def test_config_validation():
    with pytest.raises(ValueError):
        TransformerConfig(d_model=30, n_heads=4)
    with pytest.raises(ValueError):
        TransformerConfig(n_heads=8, n_kv_heads=3)
    with pytest.raises(ValueError):
        TransformerConfig(position_encoding="bogus")


def test_positional_encoding_length_check():
    model = GPT(cfg(max_seq_len=8))
    with pytest.raises(ValueError):
        model(torch.randint(1, 50, (1, 9)))


def test_tokenizer_roundtrip_padding_and_persistence(tmp_path):
    tok = Tokenizer().train(["The cat sat.", "A dog ran!"])
    ids = tok.encode("the cat sat .")
    assert ids[0] == tok.vocabulary.bos_id and ids[-1] == tok.vocabulary.eos_id
    assert tok.decode(ids) == "the cat sat ."
    assert tok.encode("zebra", add_special_tokens=False) == [tok.vocabulary.unk_id]

    batch = tok.encode_batch(["the cat", "a dog ran !"])
    assert len({len(row) for row in batch}) == 1
    assert batch[0][-1] == tok.vocabulary.pad_id

    truncated = tok.encode("the cat sat .", max_length=4)
    assert len(truncated) == 4 and truncated[-1] == tok.vocabulary.eos_id

    path = tmp_path / "vocab.json"
    tok.save(str(path))
    assert Tokenizer.load(str(path)).encode("the cat sat .") == ids


def test_loss_ignores_padding():
    loss_fn = Loss(pad_token_id=0)
    logits = torch.randn(2, 4, 10)
    targets = torch.randint(1, 10, (2, 4))
    padded = targets.clone()
    padded[:, 2:] = 0
    assert torch.allclose(loss_fn(logits, padded), loss_fn(logits[:, :2], targets[:, :2]), atol=1e-6)


def test_optimizer_schedule_and_param_groups():
    model = GPT(cfg())
    opt = Optimizer(model.parameters(), lr=1e-3, warmup_steps=10, total_steps=110, min_lr_ratio=0.1)
    assert opt.lr_at(5) == pytest.approx(5e-4)
    assert opt.lr_at(10) == pytest.approx(1e-3)
    assert opt.lr_at(60) == pytest.approx(0.55e-3)
    assert opt.lr_at(110) == pytest.approx(1e-4)
    assert opt.lr_at(500) == pytest.approx(1e-4)

    decay, no_decay = opt.optimizer.param_groups
    assert decay["weight_decay"] > 0 and no_decay["weight_decay"] == 0
    assert all(p.ndim >= 2 for p in decay["params"]) and all(p.ndim < 2 for p in no_decay["params"])


def test_metrics():
    logits = torch.tensor([[[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]]])
    targets = torch.tensor([[1, 1, 0]])
    assert Metrics.token_counts(logits, targets, ignore_index=0) == (1, 2)
    assert Metrics.perplexity(0.0) == 1.0
    assert Metrics.perplexity(50.0) == math.inf


def make_repeating_batches(n=8, vocab=20, length=12):
    pattern = torch.arange(1, vocab)
    seqs = pattern.repeat(length // len(pattern) + 2)[: length + 1]
    x, y = seqs[:-1].repeat(4, 1), seqs[1:].repeat(4, 1)
    return [(x, y)] * n


def test_training_reduces_loss_and_checkpoint_roundtrip(tmp_path):
    config = cfg(vocab_size=20, position_encoding="rotary")
    model = GPT(config)
    loss_fn = Loss(pad_token_id=0)
    trainer = Trainer(model, Optimizer(model.parameters(), lr=3e-3), loss_fn, device=torch.device("cpu"))
    data = make_repeating_batches()

    before = trainer.evaluate(data)
    path = str(tmp_path / "ckpt.pt")
    history = trainer.fit(data, epochs=15, val_loader=data, checkpoint_path=path, verbose=False)
    after = trainer.evaluate(data)
    assert after < 0.5 * before
    assert history[-1]["train_loss"] < history[0]["train_loss"]

    fresh = GPT(config)
    fresh_trainer = Trainer(fresh, Optimizer(fresh.parameters(), lr=3e-3), loss_fn, device=torch.device("cpu"))
    fresh_trainer.load_checkpoint(path)
    ids = data[0][0]
    assert torch.allclose(fresh.eval()(ids), model.eval()(ids), atol=1e-6)
    assert fresh_trainer.optimizer.step_num == trainer.optimizer.step_num

    metrics = Evaluator(model, loss_fn, device=torch.device("cpu")).evaluate(data)
    assert metrics["accuracy"] > 0.9


def test_trainer_and_evaluator_support_seq2seq_batches():
    config = cfg(vocab_size=20)
    model = Transformer(config)
    loss_fn = Loss(pad_token_id=0)
    trainer = Trainer(model, Optimizer(model.parameters(), lr=3e-3), loss_fn, device=torch.device("cpu"))

    src = torch.randint(3, 20, (4, 6))
    tgt_in = torch.randint(3, 20, (4, 5))
    tgt_out = tgt_in.clone()
    data = [(src, tgt_in, tgt_out)] * 4

    before = trainer.evaluate(data)
    for _ in range(40):
        trainer.train_epoch(data)
    assert trainer.evaluate(data) < before
    assert "perplexity" in Evaluator(model, loss_fn, device=torch.device("cpu")).evaluate(data)


def test_encoder_decoder_model_is_usable_standalone():
    model = EncoderDecoderModel(cfg()).eval()
    src, tgt = torch.randint(1, 50, (2, 5)), torch.randint(1, 50, (2, 4))
    assert model(src, tgt).shape == (2, 4, 32)
