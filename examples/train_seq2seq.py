"""Toy seq2seq task: the model learns to reverse a sequence of symbols."""
import random

import torch

from transformer import Transformer, TransformerConfig
from transformer.evaluation import Evaluator
from transformer.generation import Generator, Sampler
from transformer.models.utils import count_parameters
from transformer.training import Loss, Optimizer, Trainer

PAD, BOS, EOS = 0, 1, 2
FIRST_SYMBOL, N_SYMBOLS = 3, 10
STEPS_PER_EPOCH, EPOCHS = 50, 12


def pad(rows):
    width = max(len(r) for r in rows)
    return torch.tensor([r + [PAD] * (width - len(r)) for r in rows])


def make_batch(rng, batch_size=64):
    src, tgt_in, tgt_out = [], [], []
    for _ in range(batch_size):
        seq = [rng.randrange(FIRST_SYMBOL, FIRST_SYMBOL + N_SYMBOLS) for _ in range(rng.randint(2, 8))]
        rev = seq[::-1]
        src.append(seq)
        tgt_in.append([BOS] + rev)
        tgt_out.append(rev + [EOS])
    return pad(src), pad(tgt_in), pad(tgt_out)


def main():
    torch.manual_seed(0)
    rng = random.Random(0)

    config = TransformerConfig(
        vocab_size=FIRST_SYMBOL + N_SYMBOLS,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=32,
        dropout=0.0,
        pad_token_id=PAD,
    )
    model = Transformer(config)
    print(f"parameters: {count_parameters(model):,}")

    train_data = [make_batch(rng) for _ in range(STEPS_PER_EPOCH)]
    val_data = [make_batch(rng) for _ in range(5)]

    loss_fn = Loss(pad_token_id=PAD)
    optimizer = Optimizer(model.parameters(), lr=2e-3, warmup_steps=50, total_steps=EPOCHS * STEPS_PER_EPOCH)
    trainer = Trainer(model, optimizer, loss_fn, device=torch.device("cpu"))
    trainer.fit(train_data, epochs=EPOCHS, val_loader=val_data)

    metrics = Evaluator(model, loss_fn, device=torch.device("cpu")).evaluate(val_data)
    print("val:", {k: round(v, 4) for k, v in metrics.items()})

    generator = Generator(model, sampler=Sampler(temperature=0), eos_token_id=EOS, bos_token_id=BOS)
    src = pad([[3, 4, 5, 6], [7, 8, 9]])
    out = generator.generate(src, max_new_tokens=10)
    for s, o in zip(src.tolist(), out.tolist()):
        o = [t for t in o[1:] if t not in (PAD, EOS)]
        print(f"src {[t for t in s if t != PAD]} -> {o}")


if __name__ == "__main__":
    main()
