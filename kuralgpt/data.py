"""Data loading for kural-gpt.

Two kinds of text:

1. The Thirukkural itself: 1,330 couplets (about 60 KB). This is our *fine-tuning*
   data. Source: github.com/tk120404/thirukkural (Apache-2.0). We only use the
   Tamil couplet lines and the chapter (அதிகாரம்) names. The original text is
   around 2,000 years old and in the public domain.

2. General Tamil prose for *pretraining*: Tamil Wikipedia via the Hugging Face
   dataset `wikimedia/wikipedia` (config `20231101.ta`), licensed CC BY-SA 4.0.
   If you publish anything trained on it, credit "Tamil Wikipedia contributors".
"""

from __future__ import annotations

import json
import os
import random
import re
import unicodedata
import urllib.request
from dataclasses import dataclass

KURAL_URL = "https://raw.githubusercontent.com/tk120404/thirukkural/master/thirukkural.json"
DETAIL_URL = "https://raw.githubusercontent.com/tk120404/thirukkural/master/detail.json"

EOT = "<|endoftext|>"
CHAPTER_PREFIX = "அதிகாரம்: "  # "Chapter: "

# Tamil Unicode block is U+0B80..U+0BFF
_TAMIL = "஀-௿"
_NON_TEXT = re.compile(rf"[^{_TAMIL}0-9A-Za-z\s.,;:!?'\"()\-–—]")
_SPACES = re.compile(r"[ \t ​-‍]+")


@dataclass
class Kural:
    number: int          # 1..1330
    line1: str
    line2: str
    chapter_no: int      # 1..133
    chapter: str         # Tamil chapter name, e.g. "கல்வி"
    chapter_en: str      # English chapter name, e.g. "Learning"

    @property
    def text(self) -> str:
        return f"{self.line1}\n{self.line2}"


def _download(url: str, path: str) -> str:
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, path)
    return path


def normalize(text: str) -> str:
    """NFC-normalise, drop odd symbols, squeeze spaces. Keeps newlines."""
    text = unicodedata.normalize("NFC", text)
    text = _NON_TEXT.sub(" ", text)
    lines = [_SPACES.sub(" ", ln).strip() for ln in text.split("\n")]
    return "\n".join(ln for ln in lines if ln)


def _chapters(detail: list) -> dict[int, tuple[str, str, int, int]]:
    """Walk the nested detail.json and return {chapter_no: (ta, en, start, end)}."""
    out = {}
    for paal in detail[0]["section"]["detail"]:
        for iyal in paal["chapterGroup"]["detail"]:
            for ch in iyal["chapters"]["detail"]:
                out[ch["number"]] = (ch["name"], ch["translation"], ch["start"], ch["end"])
    return out


def load_kurals(data_dir: str = "data") -> list[Kural]:
    """Return all 1,330 kurals with their chapter names."""
    kpath = _download(KURAL_URL, os.path.join(data_dir, "thirukkural.json"))
    dpath = _download(DETAIL_URL, os.path.join(data_dir, "detail.json"))
    with open(kpath, encoding="utf-8") as f:
        raw = json.load(f)["kural"]
    with open(dpath, encoding="utf-8") as f:
        chapters = _chapters(json.load(f))
    kurals = []
    for r in raw:
        n = r["Number"]
        ch_no = (n - 1) // 10 + 1
        ta, en, start, end = chapters[ch_no]
        assert start <= n <= end
        kurals.append(Kural(n, normalize(r["Line1"]), normalize(r["Line2"]), ch_no, ta, en))
    return kurals


def format_kural(chapter: str, body: str | None = None) -> str:
    """The exact text format the model sees during fine-tuning.

        அதிகாரம்: கல்வி
        <line 1>
        <line 2><|endoftext|>

    At generation time we feed only the header (body=None) and let the model
    write the two lines.
    """
    head = f"{CHAPTER_PREFIX}{chapter}\n"
    return head if body is None else f"{head}{body}{EOT}"


def split_kurals(kurals: list[Kural], n_val_chapters: int = 7, seed: int = 1330):
    """Hold out whole chapters for validation (70 kurals by default).

    Holding out *chapters* rather than random kurals is stricter: the model
    never sees any kural about, say, friendship, so validation tells us whether
    it learned the form rather than memorised neighbouring verses.
    """
    rng = random.Random(seed)
    val_ch = set(rng.sample(range(1, 134), n_val_chapters))
    train = [k for k in kurals if k.chapter_no not in val_ch]
    val = [k for k in kurals if k.chapter_no in val_ch]
    return train, val


def load_tamil_wikipedia(out_path: str = "data/ta_wiki.txt", max_chars: int = 150_000_000,
                         config: str = "20231101.ta") -> str:
    """Stream Tamil Wikipedia from Hugging Face into one cleaned text file.

    150M characters is roughly 40-50M tokens with our tokenizer, plenty for a
    15M-parameter model on a free GPU. Articles are separated by <|endoftext|>.
    """
    if os.path.exists(out_path):
        print(f"{out_path} already exists ({os.path.getsize(out_path)/1e6:.0f} MB), reusing it")
        return out_path
    from datasets import load_dataset  # imported lazily: only needed here

    ds = load_dataset("wikimedia/wikipedia", config, split="train", streaming=True)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for i, row in enumerate(ds):
            text = normalize(row["text"])
            if len(text) < 200:  # skip stubs
                continue
            f.write(text + EOT + "\n")
            n += len(text)
            if i % 10_000 == 0:
                print(f"  {i:>7,} articles, {n/1e6:6.1f}M chars")
            if n >= max_chars:
                break
    print(f"wrote {out_path}: {n/1e6:.1f}M characters")
    return out_path


def load_smoke_corpus(out_path: str = "data/smoke_corpus.txt", data_dir: str = "data") -> str:
    """A tiny stand-in for Wikipedia, used only by the automated smoke test.

    It reuses the Tamil prose commentaries bundled in the kural JSON, so the
    notebooks can be exercised end to end without downloading Wikipedia.
    Don't use this for real training: it is small and it is *about* the Kural,
    which would leak the fine-tuning data into pretraining.
    """
    if os.path.exists(out_path):
        return out_path
    kpath = _download(KURAL_URL, os.path.join(data_dir, "thirukkural.json"))
    with open(kpath, encoding="utf-8") as f:
        raw = json.load(f)["kural"]
    with open(out_path, "w", encoding="utf-8") as f:
        for r in raw:
            for key in ("mv", "sp", "mk"):
                f.write(normalize(r[key]) + EOT + "\n")
    return out_path


def read_documents(path: str) -> list[str]:
    """Read a corpus file written by load_tamil_wikipedia into a list of documents."""
    with open(path, encoding="utf-8") as f:
        docs = f.read().split(EOT)
    return [d.strip() + EOT for d in docs if d.strip()]
