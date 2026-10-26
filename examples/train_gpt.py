"""Train a tiny GPT on a toy corpus, evaluate it and sample a continuation.

Run ``python examples/train_gpt.py --help`` for options; ``--epochs 1`` is a fast smoke test.
"""

import argparse

import torch
from torch.utils.data import DataLoader, Dataset

from transformer import GPT, TransformerConfig
from transformer.evaluation import Evaluator
from transformer.generation import Generator, Sampler
from transformer.models.utils import count_parameters
from transformer.tokenizer import Tokenizer
from transformer.training import Loss, Optimizer, Trainer

CORPUS = [
    "the cat sat on the mat .",
    "the dog sat on the rug .",
    "the cat chased the dog .",
    "the dog chased the cat .",
    "a bird sat on the tree .",
]
EPOCHS = 15


class NextTokenDataset(Dataset):
    """Sliding windows over a token stream: ``(ids[i:i+B], ids[i+1:i+B+1])``."""

    def __init__(self, token_ids, block_size):
        self.token_ids = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self):
        return len(self.token_ids) - self.block_size

    def __getitem__(self, idx):
        chunk = self.token_ids[idx : idx + self.block_size + 1]
        return chunk[:-1], chunk[1:]


def parse_args(argv=None) -> argparse.Namespace:
    """Command-line options; defaults reproduce the original example."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=128)
    parser.add_argument("--repeat", type=int, default=20, help="times the toy corpus is repeated")
    return parser.parse_args(argv)


def main(argv=None):
    """Train, evaluate and generate."""
    args = parse_args(argv)
    torch.manual_seed(0)

    tokenizer = Tokenizer().train(CORPUS)
    ids = []
    for line in CORPUS * args.repeat:
        ids.extend(tokenizer.encode(line))

    config = TransformerConfig(
        vocab_size=len(tokenizer),
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        max_seq_len=32,
        dropout=0.0,
        position_encoding="rotary",
        norm_type="rmsnorm",
        activation="swiglu",
        pad_token_id=tokenizer.vocabulary.pad_id,
    )
    model = GPT(config)
    print(f"parameters: {count_parameters(model):,}")

    loader = DataLoader(NextTokenDataset(ids, block_size=12), batch_size=16, shuffle=True)
    loss_fn = Loss(pad_token_id=config.pad_token_id)
    optimizer = Optimizer(
        model.parameters(),
        lr=3e-3,
        warmup_steps=50,
        total_steps=args.epochs * len(loader),
    )
    trainer = Trainer(model, optimizer, loss_fn, device=torch.device("cpu"))
    trainer.fit(loader, epochs=args.epochs)

    metrics = Evaluator(model, loss_fn, device=torch.device("cpu")).evaluate(loader)
    print("eval:", {k: round(v, 4) for k, v in metrics.items()})

    generator = Generator(
        model,
        sampler=Sampler(temperature=0.3, top_k=5),
        eos_token_id=tokenizer.vocabulary.eos_id,
    )
    prompt = torch.tensor([tokenizer.encode("the cat", add_special_tokens=False)])
    prompt = torch.cat([torch.tensor([[tokenizer.vocabulary.bos_id]]), prompt], dim=1)
    output = generator.generate(prompt, max_new_tokens=10)
    print("generated:", tokenizer.decode(output[0].tolist()))


if __name__ == "__main__":
    main()
