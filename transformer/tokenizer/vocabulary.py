from typing import Dict, Iterable, List, Optional


class Vocabulary:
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
        for token in tokens:
            self._add_token(token)
        return self

    def encode(self, token: str) -> int:
        return self.token_to_id.get(token, self.token_to_id["<unk>"])

    def decode(self, idx: int) -> str:
        return self.id_to_token.get(idx, "<unk>")

    def to_dict(self) -> dict:
        return {
            "special_tokens": self.special_tokens,
            "tokens": [self.id_to_token[i] for i in range(len(self))],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Vocabulary":
        return cls(data["special_tokens"]).build(data["tokens"])

    def __len__(self) -> int:
        return len(self.token_to_id)

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]
