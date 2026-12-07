"""A small BPE tokenizer for Tamil, trained from scratch.

Why not just use GPT-2's tokenizer? GPT-2 does *byte-level* BPE learned mostly
on English. Every Tamil letter is 3 bytes of UTF-8 and those bytes almost never
merged during GPT-2's training, so a single Tamil word becomes 10-20 tokens of
"confetti". A model that sees confetti wastes its tiny context window and
capacity on spelling.

Our choices:
- Start from Unicode *characters*, not bytes, so a token never splits a
  character in half (no broken output when we decode a single token).
- Normalise to NFC, so the same letter is always the same code points.
- Use the "Metaspace" trick from SentencePiece: a space becomes "▁" and is glued
  to the following word, so tokens look like "▁அகர".
- Keep "\n" as its own token, because line breaks matter for a couplet.
"""

from __future__ import annotations

from typing import Iterable

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from .data import EOT

SPECIAL_TOKENS = [EOT, "<|pad|>"]


def train_tokenizer(texts: Iterable[str], vocab_size: int = 8192, min_frequency: int = 2) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token=None, byte_fallback=False))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        # isolate the special token and newlines so BPE never merges across them
        pre_tokenizers.Split(Regex(r"<\|endoftext\|>|\n"), behavior="isolated"),
        pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="never"),
    ])
    tok.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="never")
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        limit_alphabet=400,  # Tamil + digits + Latin + punctuation fit easily
        show_progress=True,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def load_tokenizer(path: str) -> Tokenizer:
    return Tokenizer.from_file(path)


def encode(tok: Tokenizer, text: str) -> list[int]:
    return tok.encode(text).ids


def decode(tok: Tokenizer, ids: list[int]) -> str:
    return tok.decode(ids, skip_special_tokens=False)


def fertility(tokens_per_text: list[int], texts: list[str]) -> float:
    """Average tokens per whitespace-separated word. Lower is better.

    For reference, the Agaram paper reports 1.55 tokens/word on Tamil prose for
    its 64k-vocab tokenizer, versus 9.44 for Qwen2.5.
    """
    words = sum(len(t.split()) for t in texts)
    return sum(tokens_per_text) / max(words, 1)


def tokenizer_fertility(tok: Tokenizer, texts: list[str]) -> float:
    return fertility([len(tok.encode(t).ids) for t in texts], texts)
