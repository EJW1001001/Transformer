"""Toy seq2seq task: the model learns to reverse a sequence of symbols.

Run ``python examples/train_seq2seq.py --help`` for options; ``--epochs 1 --steps-per-epoch 5``
is a fast smoke test.
"""

import argparse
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
    """Right-pad a list of id lists with ``PAD`` into a ``(batch, max_len)`` tensor."""
    width = max(len(r) for r in rows)
    return torch.tensor([r + [PAD] * (width - len(r)) for r in rows])


def make_batch(rng, batch_size=64):
    """Random sequences and their reversals as ``(src, tgt_in, tgt_out)``."""
    src, tgt_in, tgt_out = [], [], []
    for _ in range(batch_size):
        seq = [rng.randrange(FIRST_SYMBOL, FIRST_SYMBOL + N_SYMBOLS) for _ in range(rng.randint(2, 8))]
        rev = seq[::-1]
        src.append(seq)
        tgt_in.append([BOS] + rev)
        tgt_out.append(rev + [EOS])
    return pad(src), pad(tgt_in), pad(tgt_out)


def parse_args(argv=None) -> argparse.Namespace:
    """Command-line options; defaults reproduce the original example."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--steps-per-epoch", type=int, default=STEPS_PER_EPOCH)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=128)
    return parser.parse_args(argv)


def main(argv=None):
    """Train on the reversal task, evaluate and decode two examples greedily."""
    args = parse_args(argv)
    torch.manual_seed(0)
    rng = random.Random(0)

    config = TransformerConfig(
        vocab_size=FIRST_SYMBOL + N_SYMBOLS,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        max_seq_len=32,
        dropout=0.0,
        pad_token_id=PAD,
    )
    model = Transformer(config)
    print(f"parameters: {count_parameters(model):,}")

    train_data = [make_batch(rng, args.batch_size) for _ in range(args.steps_per_epoch)]
    val_data = [make_batch(rng, args.batch_size) for _ in range(5)]

    loss_fn = Loss(pad_token_id=PAD)
    optimizer = Optimizer(model.parameters(), lr=2e-3, warmup_steps=50, total_steps=args.epochs * args.steps_per_epoch)
    trainer = Trainer(model, optimizer, loss_fn, device=torch.device("cpu"))
    trainer.fit(train_data, epochs=args.epochs, val_loader=val_data)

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
