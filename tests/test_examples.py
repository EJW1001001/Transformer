"""Smoke tests: every example script runs end-to-end with tiny settings."""

import importlib.util
import pathlib

import pytest

EXAMPLES = pathlib.Path(__file__).resolve().parent.parent / "examples"


def load(name):
    spec = importlib.util.spec_from_file_location(f"example_{name}", EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_quickstart_runs(capsys):
    module = load("quickstart")
    module.run_gpt_example()
    module.run_seq2seq_example()
    out = capsys.readouterr().out
    assert "torch.Size([2, 16, 1000])" in out and "torch.Size([2, 8, 1000])" in out


@pytest.mark.parametrize(
    "name, argv",
    [
        ("train_gpt", ["--epochs", "1", "--repeat", "2", "--d-model", "32", "--n-heads", "2", "--d-ff", "64"]),
        ("train_seq2seq", ["--epochs", "1", "--steps-per-epoch", "3", "--batch-size", "8", "--d-model", "32"]),
    ],
)
def test_training_example_runs_tiny(name, argv, capsys):
    load(name).main(argv)
    out = capsys.readouterr().out
    assert "epoch   1" in out and "perplexity" in out
