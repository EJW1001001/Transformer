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
    def __init__(self, token_ids, block_size):
        self.token_ids = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self):
        return len(self.token_ids) - self.block_size

    def __getitem__(self, idx):
        chunk = self.token_ids[idx : idx + self.block_size + 1]
        return chunk[:-1], chunk[1:]


def main():
    torch.manual_seed(0)

    tokenizer = Tokenizer().train(CORPUS)
    ids = []
    for line in CORPUS * 20:
        ids.extend(tokenizer.encode(line))

    config = TransformerConfig(
        vocab_size=len(tokenizer),
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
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
        total_steps=EPOCHS * len(loader),
    )
    trainer = Trainer(model, optimizer, loss_fn, device=torch.device("cpu"))
    trainer.fit(loader, epochs=EPOCHS)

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
