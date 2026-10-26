import pytest

from transformer.tokenizer import BPETokenizer

CORPUS = ["the quick brown fox jumps over the lazy dog. " * 5, "the theory of the thing is that they think"] * 10
SAMPLES = [
    "hello world",
    "  leading and trailing  ",
    "multiple    spaces   here",
    "café naïve über señor",
    "emoji \U0001f600\U0001f680 and 你好",
    "line1\nline2\r\n\n\tTabbed\n",
    "it's 100% sure, isn't it? snake_case_name 12345",
    "",
    " ",
    "\n\n",
]


@pytest.fixture(scope="module")
def tok():
    return BPETokenizer().train(CORPUS, vocab_size=400)


@pytest.fixture
def untrained():
    return BPETokenizer()


@pytest.mark.parametrize("text", SAMPLES)
def test_roundtrip_exact_trained(tok, text):
    assert tok.decode(tok.encode(text)) == text


@pytest.mark.parametrize("text", SAMPLES)
def test_roundtrip_exact_untrained(untrained, text):
    ids = untrained.encode(text, add_special_tokens=False)
    assert len(ids) == len(text.encode("utf-8"))
    assert untrained.decode(ids) == text


def test_merges_reduce_length(tok, untrained):
    text = "the quick brown fox jumps over the lazy dog. " * 3
    trained_ids = tok.encode(text, add_special_tokens=False)
    raw_ids = untrained.encode(text, add_special_tokens=False)
    assert len(trained_ids) < len(raw_ids) == len(text.encode("utf-8"))


def test_repetitive_corpus_collapses_word():
    t = BPETokenizer().train(["banana " * 50], vocab_size=300)
    assert len(t.encode(" banana", add_special_tokens=False)) == 1
    assert len(t) > 260


def test_training_stops_when_no_pairs_left():
    t = BPETokenizer().train(["ab"], vocab_size=10_000)
    assert len(t.merges) == 1
    assert len(t) == 261


def test_determinism():
    a = BPETokenizer().train(CORPUS, vocab_size=350)
    b = BPETokenizer().train(list(CORPUS), vocab_size=350)
    assert a.merges == b.merges
    assert a.encode("the thing") == b.encode("the thing")


def test_retraining_resets_state():
    t = BPETokenizer().train(CORPUS, vocab_size=350)
    merges = list(t.merges)
    t.train(CORPUS, vocab_size=350)
    assert t.merges == merges


def test_vocab_size_bounds_length(tok):
    assert 260 < len(tok) <= 400
    assert len(tok.vocabulary) == len(tok)
    small = BPETokenizer().train(CORPUS, vocab_size=270)
    assert len(small) == 270


def test_save_load_identity(tok, tmp_path):
    path = tmp_path / "bpe.json"
    tok.save(str(path))
    loaded = BPETokenizer.load(str(path))
    assert loaded.merges == tok.merges
    assert len(loaded) == len(tok)
    for text in SAMPLES + CORPUS:
        assert loaded.encode(text) == tok.encode(text)
        assert loaded.decode(loaded.encode(text)) == text


def test_encode_batch_padding(tok):
    texts = ["hi", "the quick brown fox jumps over the lazy dog"]
    batch = tok.encode_batch(texts)
    assert len({len(row) for row in batch}) == 1
    assert batch[0][-1] == tok.vocabulary.pad_id
    assert batch[1][-1] == tok.vocabulary.eos_id
    assert batch[0][: len(tok.encode("hi"))] == tok.encode("hi")
    assert tok.encode_batch([]) == []


def test_max_length_truncation_keeps_eos_last(tok):
    text = "the quick brown fox jumps over the lazy dog"
    for max_length in (2, 3, 5, 8):
        ids = tok.encode(text, max_length=max_length)
        assert len(ids) == max_length
        assert ids[0] == tok.vocabulary.bos_id
        assert ids[-1] == tok.vocabulary.eos_id
    assert tok.encode(text, max_length=0) == [tok.vocabulary.bos_id, tok.vocabulary.eos_id]
    assert len(tok.encode(text, add_special_tokens=False, max_length=4)) == 4
    short = tok.encode("hi", max_length=100)
    assert len(short) == len(tok.encode("hi"))


def test_special_token_ids(tok):
    v = tok.vocabulary
    assert (v.pad_id, v.unk_id, v.bos_id, v.eos_id) == (0, 1, 2, 3)
    ids = tok.encode("abc")
    assert ids[0] == 2 and ids[-1] == 3
    assert tok.encode("abc", add_special_tokens=False) == ids[1:-1]
    assert all(i >= 4 for i in ids[1:-1])


def test_literal_special_tokens_in_text_map_to_special_ids(tok):
    ids = tok.encode("a<eos>b", add_special_tokens=False)
    assert tok.vocabulary.eos_id in ids
    assert ids.count(tok.vocabulary.eos_id) == 1
    assert tok.decode(ids, skip_special_tokens=False) == "a<eos>b"
    assert tok.decode(ids) == "ab"


def test_skip_special_tokens_flag(tok):
    ids = tok.encode("hello")
    assert tok.decode(ids) == "hello"
    assert tok.decode(ids, skip_special_tokens=False) == "<bos>hello<eos>"


def test_vocab_size_error():
    with pytest.raises(ValueError):
        BPETokenizer().train(CORPUS, vocab_size=259)
    BPETokenizer().train(CORPUS, vocab_size=260)


def test_minimum_vocab_size_has_no_merges():
    t = BPETokenizer().train(CORPUS, vocab_size=260)
    assert t.merges == [] and len(t) == 260


def test_unseen_characters_never_unk(tok):
    text = "Жук ☃ \U0001f9d1‍\U0001f4bb \x00\x7f 한글"
    ids = tok.encode(text)
    assert tok.vocabulary.unk_id not in ids
    assert tok.decode(ids) == text


def test_decode_bogus_ids_does_not_crash(tok):
    assert isinstance(tok.decode([-5, 10**9, 999999, 4.5, None, "x", True]), str)
    assert tok.decode([]) == ""
    good = tok.encode("hello")
    assert tok.decode(good[:1] + [-1, 10**6] + good[1:]) == "hello"


def test_partial_utf8_uses_replacement(tok):
    ids = tok.encode("\U0001f600", add_special_tokens=False)
    assert tok.decode(ids[:1]) == "�" or len(ids) == 1
    lone = [4 + 0xF0]
    assert "�" in tok.decode(lone)
