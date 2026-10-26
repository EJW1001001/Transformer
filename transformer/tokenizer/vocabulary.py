"""Bidirectional token <-> id mapping with special tokens."""

from typing import Dict, Iterable, List, Optional


class Vocabulary:
    """Insertion-ordered vocabulary.

    Special tokens get the first ids; by default ``<pad>=0, <unk>=1, <bos>=2, <eos>=3``.
    A custom ``special_tokens`` list must still contain those four names, because the
    ``*_id`` properties look them up.

    Args:
        special_tokens: Tokens to register first.
    """

    def __init__(self, special_tokens: Optional[List[str]] = None):
        self.special_tokens = special_tokens or ["<pad>", "<unk>", "<bos>", "<eos>"]
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        for token in self.special_tokens:
            self._add_token(token)

    def _add_token(self, token: str) -> int:
        if token not in self.token_to_id:
            idx = len(self.token_to_id)
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token
        return self.token_to_id[token]

    def build(self, tokens: Iterable[str]) -> "Vocabulary":
        """Add every unseen token in order; returns ``self`` for chaining."""
        for token in tokens:
            self._add_token(token)
        return self

    def encode(self, token: str) -> int:
        """Id of ``token``, or ``unk_id`` if unknown."""
        return self.token_to_id.get(token, self.token_to_id["<unk>"])

    def decode(self, idx: int) -> str:
        """Token for ``idx``, or ``"<unk>"`` if out of range."""
        return self.id_to_token.get(idx, "<unk>")

    def to_dict(self) -> dict:
        """JSON-serialisable representation (see :meth:`from_dict`)."""
        return {
            "special_tokens": self.special_tokens,
            "tokens": [self.id_to_token[i] for i in range(len(self))],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Vocabulary":
        """Inverse of :meth:`to_dict`."""
        return cls(data["special_tokens"]).build(data["tokens"])

    def __len__(self) -> int:
        return len(self.token_to_id)

    @property
    def pad_id(self) -> int:
        """Id of ``<pad>``."""
        return self.token_to_id["<pad>"]

    @property
    def unk_id(self) -> int:
        """Id of ``<unk>``."""
        return self.token_to_id["<unk>"]

    @property
    def bos_id(self) -> int:
        """Id of ``<bos>``."""
        return self.token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        """Id of ``<eos>``."""
        return self.token_to_id["<eos>"]
