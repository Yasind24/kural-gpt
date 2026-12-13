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


def test_strict_meter_thalai_and_elision():
    # Kural 11: வான்நின்று உலகம் needs kutriyalukaram elision to scan
    real = "வான்நின்று உலகம் வழங்கி வருதலால்\nதான்அமிழ்தம் என்றுணரற் பாற்று."
    assert check(real).venba_strict
    # word-swapped fake (KuralBench venba_check style): feet are legal, the links are not
    fake = "கற்றதனால் ஆய பயனென்கொல் தொழாஅர்\nநற்றாள் வாலறிவன் எனின்."
    assert check(fake).venba_ok and not check(fake).venba_strict


def test_constrained_decoder_always_gives_4_3():
    from kuralgpt.model import GPT, GPTConfig
    from kuralgpt.sample import KuralDecoder
    from kuralgpt.tokenizer import train_tokenizer
    from kuralgpt.data import EOT, format_kural
    texts = [format_kural("கல்வி", k.text) + EOT for k in load_kurals()[:300]]
    tok = train_tokenizer(texts, vocab_size=600)
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=tok.get_vocab_size(), n_layer=1, n_head=2, n_embd=32, block_size=128))
    dec = KuralDecoder(model, tok, real_texts=[k.text for k in load_kurals()])
    for seed in range(3):
        out = dec.write("கல்வி", seed=seed, tries=8)
        assert check(out).shape_4_3, out


def test_write_best_survives_benchmark_patching():
    from functools import partial
    from kuralgpt.model import GPT, GPTConfig
    from kuralgpt.sample import KuralDecoder
    from kuralgpt.data import EOT, format_kural
    texts = [format_kural("கல்வி", k.text) + EOT for k in load_kurals()[:300]]
    tok = train_tokenizer(texts, vocab_size=600)
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=tok.get_vocab_size(), n_layer=1, n_head=2, n_embd=32, block_size=128))
    dec = KuralDecoder(model, tok, real_texts=[k.text for k in load_kurals()])
    dec.write = partial(dec.write_best, n=2, tries=4)   # what benchmark.py --best-of does
    assert check(dec.write("கல்வி", seed=0)).shape_4_3


def test_hf_decoder_with_byte_level_bpe():
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from kuralgpt.hf_decode import HFKuralDecoder
    texts = [k.text for k in load_kurals()[:400]]
    bt = Tokenizer(models.BPE())
    bt.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bt.decoder = decoders.ByteLevel()
    bt.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=800, special_tokens=["<|endoftext|>"],
                                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=bt, eos_token="<|endoftext|>")
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_layer=1, n_head=2, n_embd=32, n_positions=512)).eval()
    dec = HFKuralDecoder(model, tok, real_texts=[k.text for k in load_kurals()])
    out = dec.write("கல்வி", seed=0, tries=6)
    assert check(out).shape_4_3, out
    # the KV-cache path samples exactly what the plain path does
    from kuralgpt.sample import KuralDecoder
    ids = dec._prompt_ids("கல்வி")
    torch.manual_seed(1)
    plain = KuralDecoder._candidates(dec, ids, True, 6, 0.8, 50)
    torch.manual_seed(1)
    cached = dec._candidates(ids, True, 6, 0.8, 50)
    assert [w for _, w in plain] == [w for _, w in cached]
