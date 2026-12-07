import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.chdir(os.path.join(os.path.dirname(__file__), ".."))

from kuralgpt.data import format_kural, load_kurals, split_kurals  # noqa: E402
from kuralgpt.meter import asai, check, score  # noqa: E402
from kuralgpt.model import GPT, GPTConfig  # noqa: E402
from kuralgpt.tokenizer import decode, encode, train_tokenizer  # noqa: E402


def test_kurals_load_and_split():
    ks = load_kurals()
    assert len(ks) == 1330 and ks[0].chapter_no == 1 and ks[-1].chapter_no == 133
    train, val = split_kurals(ks)
    assert len(val) == 70 and not ({k.chapter_no for k in train} & {k.chapter_no for k in val})


def test_tokenizer_round_trip():
    texts = [format_kural(k.chapter, k.text) for k in load_kurals()]
    tok = train_tokenizer(texts, vocab_size=600)
    assert all(decode(tok, encode(tok, t)) == t for t in texts)


def test_asai():
    assert asai("நாள்") == ["N"]
    assert asai("மலர்") == ["R"]
    assert asai("காசு") == ["N", "N"]
    assert asai("பிறப்பு") == ["R", "N"]


def test_meter_separates_real_from_random():
    import random
    real = [k.text for k in load_kurals()]
    words = [w for t in real for w in t.split()]
    rng = random.Random(0)
    fake = [" ".join(rng.sample(words, 4)) + "\n" + " ".join(rng.sample(words, 3)) for _ in range(300)]
    assert check(real[0]).venba_ok
    assert score(real)["venba_ok"] > 0.8 > 0.2 > score(fake)["venba_ok"]


def test_model_is_causal():
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=2, n_embd=16)).eval()
    x = torch.randint(0, 50, (1, 12))
    y = x.clone(); y[0, 8] = (y[0, 8] + 1) % 50
    a, _ = m(x); b, _ = m(y)
    assert torch.allclose(a[:, :8], b[:, :8], atol=1e-6)
    m.set_save_attention(True)
    c, _ = m(x)
    assert torch.allclose(a, c, atol=1e-5)          # explicit attention == fused attention
    assert m.attention_maps()[0].shape == (1, 2, 12, 12)
