import json
import re
from typing import List, Optional

from .vocabulary import Vocabulary


class Tokenizer:
    """Word-level tokenizer: lowercases and splits into words and punctuation marks."""

    def __init__(self, vocabulary: Optional[Vocabulary] = None):
        self.vocabulary = vocabulary or Vocabulary()

    @staticmethod
    def _pre_tokenize(text: str) -> List[str]:
        return re.findall(r"\w+|[^\w\s]", text.lower())

    def train(self, corpus: List[str]) -> "Tokenizer":
        for text in corpus:
            self.vocabulary.build(self._pre_tokenize(text))
        return self

    def encode(self, text: str, add_special_tokens: bool = True, max_length: Optional[int] = None) -> List[int]:
        ids = [self.vocabulary.encode(t) for t in self._pre_tokenize(text)]
        if max_length is not None:
            ids = ids[: max(max_length - (2 if add_special_tokens else 0), 0)]
        if add_special_tokens:
            ids = [self.vocabulary.bos_id] + ids + [self.vocabulary.eos_id]
        return ids

    def encode_batch(
        self, texts: List[str], add_special_tokens: bool = True, max_length: Optional[int] = None
    ) -> List[List[int]]:
        """Encode several texts and right-pad them to the longest one."""
        batch = [self.encode(t, add_special_tokens, max_length) for t in texts]
        width = max((len(ids) for ids in batch), default=0)
        return [ids + [self.vocabulary.pad_id] * (width - len(ids)) for ids in batch]

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        special_ids = {self.vocabulary.pad_id, self.vocabulary.bos_id, self.vocabulary.eos_id}
        tokens = [self.vocabulary.decode(i) for i in ids if not (skip_special_tokens and i in special_ids)]
        return " ".join(tokens)

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.vocabulary.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "Tokenizer":
        with open(path, encoding="utf-8") as f:
            return cls(Vocabulary.from_dict(json.load(f)))

    def __len__(self) -> int:
        return len(self.vocabulary)
