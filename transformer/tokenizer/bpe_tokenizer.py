import json
import numbers
import re
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

from .vocabulary import Vocabulary

_PRE_TOKEN_PATTERN = re.compile(r"'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")


class BPEVocabulary(Vocabulary):
    """Special tokens plus the byte-level BPE units; token_bytes[i] is the byte string behind id i."""

    def __init__(self, special_tokens: Optional[List[str]] = None):
        super().__init__(special_tokens)
        self.token_bytes: List[bytes] = [t.encode("utf-8") for t in self.special_tokens]

    def reset(self, merges: List[Tuple[int, int]]) -> None:
        self.token_bytes = self.token_bytes[: len(self.special_tokens)]
        self.token_bytes += [bytes([b]) for b in range(256)]
        for a, b in merges:
            self.token_bytes.append(self.token_bytes[a] + self.token_bytes[b])

    def decode(self, idx: int) -> str:
        if 0 <= idx < len(self.token_bytes):
            return self.token_bytes[idx].decode("utf-8", errors="replace")
        return "<unk>"

    def __len__(self) -> int:
        return len(self.token_bytes)


class BPETokenizer:
    """Byte-level BPE tokenizer with GPT-2-style pre-tokenization (stdlib only)."""

    def __init__(self, special_tokens: Optional[List[str]] = None, merges: Optional[List[Tuple[int, int]]] = None):
        self.vocabulary = BPEVocabulary(special_tokens)
        self._num_special = len(self.vocabulary.special_tokens)
        self._special_pattern = re.compile("(" + "|".join(re.escape(t) for t in self.vocabulary.special_tokens) + ")")
        self._set_merges(merges or [])

    def _set_merges(self, merges: List[Tuple[int, int]]) -> None:
        self.merges: List[Tuple[int, int]] = [tuple(m) for m in merges]
        self._ranks: Dict[Tuple[int, int], int] = {pair: rank for rank, pair in enumerate(self.merges)}
        self._merged_id = {pair: self._num_special + 256 + rank for pair, rank in self._ranks.items()}
        self._cache: Dict[str, List[int]] = {}
        self.vocabulary.reset(self.merges)

    @staticmethod
    def _pre_tokenize(text: str) -> List[str]:
        return _PRE_TOKEN_PATTERN.findall(text)

    @staticmethod
    def _merge_word(word: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
        out: List[int] = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(word[i])
                i += 1
        return out

    def train(self, corpus: List[str], vocab_size: int) -> "BPETokenizer":
        base = self._num_special + 256
        if vocab_size < base:
            raise ValueError(f"vocab_size must be at least {base} (special tokens + 256 bytes), got {vocab_size}")

        word_freq: Counter = Counter()
        for text in corpus:
            for piece in self._special_pattern.split(text):
                if piece and piece not in self.vocabulary.token_to_id:
                    word_freq.update(self._pre_tokenize(piece))

        words = [[self._num_special + b for b in w.encode("utf-8")] for w in word_freq]
        freqs = list(word_freq.values())
        pair_counts: Dict[Tuple[int, int], int] = {}
        where: Dict[Tuple[int, int], Set[int]] = {}
        for idx, word in enumerate(words):
            for pair in zip(word, word[1:]):
                pair_counts[pair] = pair_counts.get(pair, 0) + freqs[idx]
                where.setdefault(pair, set()).add(idx)

        merges: List[Tuple[int, int]] = []
        while len(merges) < vocab_size - base and pair_counts:
            best = max(pair_counts, key=lambda p: (pair_counts[p], -p[0], -p[1]))
            new_id = base + len(merges)
            merges.append(best)
            for idx in sorted(where.pop(best)):
                word = words[idx]
                for pair in zip(word, word[1:]):
                    pair_counts[pair] -= freqs[idx]
                    if pair_counts[pair] == 0:
                        del pair_counts[pair]
                word = self._merge_word(word, best, new_id)
                words[idx] = word
                for pair in zip(word, word[1:]):
                    pair_counts[pair] = pair_counts.get(pair, 0) + freqs[idx]
                    where.setdefault(pair, set()).add(idx)
            pair_counts.pop(best, None)

        self._set_merges(merges)
        return self

    def _bpe(self, pre_token: str) -> List[int]:
        cached = self._cache.get(pre_token)
        if cached is not None:
            return cached
        ids = [self._num_special + b for b in pre_token.encode("utf-8")]
        while len(ids) > 1:
            pair = min(zip(ids, ids[1:]), key=lambda p: self._ranks.get(p, len(self._ranks)))
            if pair not in self._ranks:
                break
            ids = self._merge_word(ids, pair, self._merged_id[pair])
        self._cache[pre_token] = ids
        return ids

    def encode(self, text: str, add_special_tokens: bool = True, max_length: Optional[int] = None) -> List[int]:
        ids: List[int] = []
        for piece in self._special_pattern.split(text):
            if piece in self.vocabulary.token_to_id:
                ids.append(self.vocabulary.token_to_id[piece])
            else:
                for pre_token in self._pre_tokenize(piece):
                    ids.extend(self._bpe(pre_token))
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
        skipped = {self.vocabulary.pad_id, self.vocabulary.bos_id, self.vocabulary.eos_id}
        token_bytes = self.vocabulary.token_bytes
        out = bytearray()
        for i in ids:
            if isinstance(i, bool) or not isinstance(i, numbers.Integral) or not 0 <= i < len(token_bytes):
                continue
            if skip_special_tokens and i in skipped:
                continue
            out += token_bytes[i]
        return out.decode("utf-8", errors="replace")

    def save(self, path: str):
        data = {"special_tokens": self.vocabulary.special_tokens, "merges": [list(m) for m in self.merges]}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["special_tokens"], [tuple(m) for m in data["merges"]])

    def __len__(self) -> int:
        return len(self.vocabulary)
