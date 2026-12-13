"""Copy check against classical Tamil verse, not just the Kural.

Agaram 2.5B has read a lot of classical Tamil. When the decoder pushes it off memorised
kurals, it can still hand back a line from another poem: one "original" kural it wrote was
Avvaiyar's "அற்ற குளத்தின் அறுநீர்ப் பறவைபோல்" (Moothurai 17), with one letter changed.
A word n-gram check against the 1,330 kurals can't see that, for two reasons:
the source isn't the Kural, and sandhi spelling (குளத்தின் / குளத்தில்) breaks exact word matches.

So `VerseIndex` works on *letters*, not words:
  - each line is reduced to its Tamil letters (spaces and punctuation dropped, so
    "பறவை போல்" and "பறவைபோல்" look the same);
  - a generated line counts as **borrowed** when most of its letter 3-grams (default 60%)
    appear inside a single line, or two consecutive lines, of some reference poem.

Reference texts (all downloaded at run time, none stored in this repo):
  - the Thirukkural: tk120404/thirukkural, Apache-2.0
  - Sentamizh Corpus (indic-corpora/sentamizh-corpus, Apache-2.0): Purananuru, Akananuru,
    Kuruntokai, Natrinai, Silappatikaram, Manimekalai, Thevaram, Divya Prabandham,
    Thirumanthiram (about 65k lines). Its texts were extracted from Project Madurai.
  - venba5k (RajuKandasamy/venba5k on Hugging Face, GPL-3.0): about 5,000 didactic venbas
    (mostly Naladiyar) with commentary, used here only as a lookup list.
Not covered: Avvaiyar's Moothurai and Nalvazhi (no openly licensed copy found), so the
Avvaiyar line above is caught only by the judge's own "source" field, not by this index.
The poems themselves are centuries old and in the public domain.
"""

from __future__ import annotations

import csv
import glob
import io
import json
import os
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass

from .meter import CONSONANTS, PULLI, SIGNS_LONG, SIGNS_SHORT

SENTAMIZH_REPO = "https://github.com/indic-corpora/sentamizh-corpus"
SENTAMIZH_COMMIT = "e833395c0535915e82156ac9d912836cabec9a29"
_SIGNS = SIGNS_LONG | SIGNS_SHORT | {PULLI}
_NOT_TAMIL = re.compile(r"[^஀-௿]")


def tamil_letters(text: str) -> list[str]:
    """Tamil letters (consonant + sign kept together), ignoring everything that isn't Tamil."""
    s = _NOT_TAMIL.sub("", text)
    out: list[str] = []
    for c in s:
        if c in _SIGNS and out and out[-1][-1] in CONSONANTS:
            out[-1] += c
        else:
            out.append(c)
    return out


def _grams(ls: list[str], n: int) -> set[tuple]:
    return {tuple(ls[i:i + n]) for i in range(len(ls) - n + 1)}


@dataclass
class Match:
    line: str          # the generated line
    source: str        # which reference text
    ref: str           # the reference passage it matched
    score: float       # share of the generated line's letter 3-grams found in ref


class VerseIndex:
    """Fuzzy line lookup over a reference corpus of poems.

    >>> idx = VerseIndex({"Moothurai": ["அற்ற குளத்தின் அறுநீர்ப் பறவைபோல்\\nஉற்றுழித் தீர்வார் உறவல்லர்"]})
    >>> idx.borrowed("அற்ற குளத்தில் அறுநீர்ப் பறவைபோல்\\nபுதிய வரி ஒன்று")[0].source
    'Moothurai'
    """

    def __init__(self, sources: dict[str, list[str]], n: int = 3, window: int = 60,
                 max_df: int = 3000):
        self.n, self.max_df = n, max_df
        self.passages: list[tuple[str, str, set]] = []    # (source, text, grams)
        inv: dict[tuple, list[int]] = defaultdict(list)
        for src, poems in sources.items():
            for poem in poems:
                lines = [ln.strip() for ln in poem.split("\n") if ln.strip()]
                units = lines + [a + " " + b for a, b in zip(lines, lines[1:])]
                for u in units:
                    ls = tamil_letters(u)
                    # long unbroken lines (some texts have no line breaks): overlapping windows
                    spans = [ls] if len(ls) <= window * 4 // 3 else \
                        [ls[i:i + window] for i in range(0, len(ls) - window // 2, window // 2)]
                    for sp in spans:
                        g = _grams(sp, n)
                        if not g:
                            continue
                        pid = len(self.passages)
                        self.passages.append((src, "".join(sp) if sp is not ls else u, g))
                        for x in g:
                            inv[x].append(pid)
        self.inv = dict(inv)
        self.sizes = Counter(s for s, _, _ in self.passages)

    def best(self, line: str, exclude: set[str] | None = None) -> Match | None:
        """The reference passage that contains the largest share of this line's letter 3-grams."""
        q = _grams(tamil_letters(line), self.n)
        if not q:
            return None
        hits: Counter = Counter()
        for g in q:
            ids = self.inv.get(g, ())
            if len(ids) <= self.max_df:
                hits.update(ids)
        best = None
        for pid, _ in hits.most_common(30):
            src, text, g = self.passages[pid]
            if exclude and src in exclude:
                continue
            s = len(q & g) / len(q)
            if best is None or s > best.score:
                best = Match(line, src, text, s)
        return best

    def borrowed(self, text: str, threshold: float = 0.6, exclude: set[str] | None = None) -> list[Match]:
        """Lines of `text` that come (nearly) verbatim from a reference poem."""
        out = []
        for ln in (x.strip() for x in text.split("\n")):
            m = self.best(ln, exclude) if ln else None
            if m and m.score >= threshold:
                out.append(m)
        return out


# ---------------------------------------------------------------- reference texts
def sentamizh_poems(cache: str = "/tmp/sentamizh-corpus") -> dict[str, list[str]]:
    """Nine classical texts from the Sentamizh Corpus (Apache-2.0), cloned at a fixed commit."""
    if not os.path.isdir(cache):
        subprocess.run(["git", "clone", "-q", SENTAMIZH_REPO, cache], check=True)
        subprocess.run(["git", "-C", cache, "checkout", "-q", SENTAMIZH_COMMIT], check=True)
    out: dict[str, list[str]] = {}
    for f in sorted(glob.glob(os.path.join(cache, "data", "processed", "*_All.json"))):
        rows = json.load(open(f, encoding="utf-8"))
        name = os.path.basename(f).split("_")[0]
        out[name] = [r["classical_tamil"] for r in rows if r.get("classical_tamil")]
    return out


def venba5k_all() -> list[str]:
    """Every poem in venba5k (GPL-3.0; mostly Naladiyar), without headings or commentary.

    Each row is: section headings, sometimes "பாடல்:", the poem, then commentary
    (குறிப்புரை / பதவுரை / கருத்து / விளக்கம் ...). Needs huggingface.co.
    """
    from huggingface_hub import hf_hub_download
    raw = open(hf_hub_download("RajuKandasamy/venba5k", "venba.csv", repo_type="dataset"),
               encoding="utf-8").read()
    stop = re.compile(r"^\s*(குறிப்புரை|பதவுரை|கருத்து|விளக்கம்|பொருள்|உரை)\s*:")
    poems = []
    for r in csv.reader(io.StringIO(raw)):
        cell = r[0] if r else ""
        if "பாடல்:" in cell:
            cell = cell.split("பாடல்:", 1)[1]
        lines = []
        for ln in cell.split("\n"):
            if stop.match(ln):
                break
            if len(ln.split()) >= 3 or (lines and ln.strip()):
                lines.append(ln.strip())     # headings are 1-2 words; poem lines have 3+ feet
        if len(lines) >= 2:
            poems.append("\n".join(lines))
    return poems


def default_index(real_kurals: list[str] | None = None, venba5k: bool = True, log=print) -> VerseIndex:
    """Kural + Sentamizh (+ venba5k when Hugging Face is reachable)."""
    src: dict[str, list[str]] = {}
    if real_kurals:
        src["Thirukkural"] = list(real_kurals)
    src.update(sentamizh_poems())
    if venba5k:
        try:
            src["venba5k"] = venba5k_all()
        except Exception as e:                       # e.g. no access to huggingface.co
            log(f"venba5k skipped: {e.__class__.__name__}")
    idx = VerseIndex(src)
    log("verse index: " + ", ".join(f"{k} {len(v)}" for k, v in src.items())
        + f" poems -> {len(idx.passages):,} passages")
    return idx
