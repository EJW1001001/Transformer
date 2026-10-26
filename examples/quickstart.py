import torch

from transformer import TransformerConfig, GPT, Transformer
from transformer.generation import Generator, Sampler


def run_gpt_example():
    config = TransformerConfig(
        vocab_size=1000,
        d_model=128,
        n_layers=4,
        n_heads=4,
        d_ff=512,
        max_seq_len=64,
        position_encoding="rotary",
        norm_type="rmsnorm",
        activation="swiglu",
    )
    model = GPT(config)

    input_ids = torch.randint(0, config.vocab_size, (2, 16))
    logits = model(input_ids)
    print("GPT logits shape:", logits.shape)

    generator = Generator(model, sampler=Sampler(temperature=0.8, top_k=50))
    generated = generator.generate(input_ids[:, :4], max_new_tokens=10)
    print("Generated sequence shape:", generated.shape)


def run_seq2seq_example():
    config = TransformerConfig(
        vocab_size=1000,
        d_model=128,
        n_layers=3,
        n_heads=4,
        d_ff=512,
        max_seq_len=64,
    )
    model = Transformer(config)

    src_ids = torch.randint(0, config.vocab_size, (2, 10))
    tgt_ids = torch.randint(0, config.vocab_size, (2, 8))
    logits = model(src_ids, tgt_ids)
    print("Transformer logits shape:", logits.shape)


if __name__ == "__main__":
    run_gpt_example()
    run_seq2seq_example()
