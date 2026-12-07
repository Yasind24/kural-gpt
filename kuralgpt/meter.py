"""The kural meter exam: a cheap, objective eval for generated couplets.

A kural is a *kural venba*: two lines, 4 feet (சீர்) then 3 feet, 7 in total.
In printed text a foot is (almost always) one whitespace-separated word, so
"4 + 3 words" is a good first check.

Level 2 goes inside the words. Tamil prosody (யாப்பு) builds feet from
syllable units called அசை:
    நேர் (ner)   = one short or long letter, plus any following consonant-only letters
    நிரை (nirai) = a short letter followed by another letter (short or long), plus consonants
Venba rules we check (a simplified version of the real thing):
    - every foot except the last has 2 asai, or 3 asai ending in ner
      (a 3-asai foot ending in nirai, a "kani" foot, is not allowed in venba)
    - the last foot is a single asai (நாள் / மலர்) or ner/nirai + a final "u"
      sound (காசு / பிறப்பு)
We ignore the linking rule (தளை) between feet. That is a fine exercise if you
want to go further.

Everything here is pure Python so you can run it on any text.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from .data import EOT

# ---- Tamil letters -----------------------------------------------------------
VOWELS_SHORT = set("அஇஉஎஒ")
VOWELS_LONG = set("ஆஈஊஏஐஓஔ")
CONSONANTS = set("கஙசஞடணதநபமயரலவழளறனஜஷஸஹ")
SIGNS_SHORT = set("ிுெொ")
SIGNS_LONG = set("ாீூேைோௌ")
PULLI = "்"
AYTHAM = "ஃ"
_TAMIL_RE = re.compile(r"^[஀-௿]+$")
_PUNCT = ".,;:!?'\"()-–—"


def letters(word: str) -> list[str]:
    """Split a Tamil word into letters labelled 'S' (short), 'L' (long) or 'C' (consonant only)."""
    out = []
    chars = [c for c in word if c not in _PUNCT]
    i = 0
    while i < len(chars):
        c = chars[i]
        nxt = chars[i + 1] if i + 1 < len(chars) else ""
        if c in VOWELS_SHORT:
            out.append("S"); i += 1
        elif c in VOWELS_LONG:
            out.append("L"); i += 1
        elif c == AYTHAM:
            out.append("C"); i += 1
        elif c in CONSONANTS:
            if nxt == PULLI:
                out.append("C"); i += 2
            elif nxt in SIGNS_LONG:
                out.append("L"); i += 2
            elif nxt in SIGNS_SHORT:
                out.append("S"); i += 2
            else:
                out.append("S"); i += 1          # bare consonant carries a short "a"
        else:
            i += 1                               # ignore anything else
    return out


def asai(word: str) -> list[str]:
    """Split a word into ner ('N') and nirai ('R') units."""
    ls = letters(word)
    units, i = [], 0
    while i < len(ls):
        if ls[i] == "C":                         # stray consonant: attach to previous unit
            i += 1
            continue
        if ls[i] == "S" and i + 1 < len(ls) and ls[i + 1] in ("S", "L"):
            units.append("R"); i += 2            # short + (short|long) = nirai
        else:
            units.append("N"); i += 1            # a single short or long = ner
        while i < len(ls) and ls[i] == "C":      # following consonants join this unit
            i += 1
    return units


def ends_in_u(word: str) -> bool:
    w = word.rstrip(_PUNCT)
    return w.endswith("ு") or w.endswith("உ")


def foot_ok(word: str, last: bool) -> bool:
    a = asai(word)
    if last:
        return len(a) == 1 or (len(a) == 2 and ends_in_u(word))
    return len(a) == 2 or (len(a) == 3 and a[-1] == "N")


# ---- whole couplets ----------------------------------------------------------
@dataclass
class KuralCheck:
    text: str
    lines: list[str]
    words: list[list[str]]
    two_lines: bool
    shape_4_3: bool
    tamil_only: bool
    feet_ok: float             # fraction of feet obeying the venba foot rules
    venba_ok: bool             # 4+3 and every foot ok
    notes: list[str] = field(default_factory=list)


def parse(text: str) -> list[str]:
    text = text.split(EOT)[0]
    return [ln.strip() for ln in text.strip().split("\n") if ln.strip()]


def check(text: str) -> KuralCheck:
    lines = parse(text)
    words = [ln.split() for ln in lines]
    two = len(lines) == 2
    shape = two and len(words[0]) == 4 and len(words[1]) == 3
    flat = [w for ws in words for w in ws]
    tamil = bool(flat) and all(_TAMIL_RE.match(w.strip(_PUNCT) or "x") for w in flat)
    oks = [foot_ok(w, last=(i == len(flat) - 1)) for i, w in enumerate(flat)]
    feet = sum(oks) / len(oks) if oks else 0.0
    notes = []
    if not two:
        notes.append(f"{len(lines)} lines")
    elif not shape:
        notes.append(f"{len(words[0])}+{len(words[1])} words")
    if not tamil:
        notes.append("non-Tamil characters")
    return KuralCheck(text, lines, words, two, shape, tamil, feet, shape and all(oks), notes)


def longest_shared_run(words: list[str], corpus_ngrams: dict[int, set]) -> int:
    """Longest run of consecutive words that also appears in some real kural."""
    best = 0
    for n in sorted(corpus_ngrams):
        grams = corpus_ngrams[n]
        if any(tuple(words[i:i + n]) in grams for i in range(len(words) - n + 1)):
            best = n
    return best


def build_ngrams(real_texts: list[str], max_n: int = 7) -> dict[int, set]:
    out = {n: set() for n in range(1, max_n + 1)}
    for t in real_texts:
        ws = [w.strip(_PUNCT) for w in " ".join(parse(t)).split()]
        for n in out:
            for i in range(len(ws) - n + 1):
                out[n].add(tuple(ws[i:i + n]))
    return out


def score(samples: list[str], real_texts: list[str] | None = None,
          known_words: set[str] | None = None) -> dict:
    """Aggregate report over many generated couplets.

    real_texts: the true kurals, to measure copying (memorisation).
    known_words: a vocabulary (e.g. from Tamil Wikipedia + the Kural) to measure
                 how many generated words are real words rather than invented ones.
    """
    checks = [check(s) for s in samples]
    n = max(len(checks), 1)
    rep = {
        "n": len(checks),
        "two_lines": sum(c.two_lines for c in checks) / n,
        "shape_4_3": sum(c.shape_4_3 for c in checks) / n,
        "tamil_only": sum(c.tamil_only for c in checks) / n,
        "feet_ok": sum(c.feet_ok for c in checks) / n,
        "venba_ok": sum(c.venba_ok for c in checks) / n,
        "shapes": Counter(
            "+".join(str(len(w)) for w in c.words) if c.words else "empty" for c in checks
        ).most_common(5),
    }
    if real_texts is not None:
        real_norm = {" ".join(parse(t)) for t in real_texts}
        grams = build_ngrams(real_texts)
        runs = [longest_shared_run([w.strip(_PUNCT) for ws in c.words for w in ws], grams) for c in checks]
        rep["exact_copies"] = sum(" ".join(c.lines) in real_norm for c in checks) / n
        rep["copied_4plus_words"] = sum(r >= 4 for r in runs) / n
    if known_words is not None:
        ws = [w.strip(_PUNCT) for c in checks for l in c.words for w in l]
        rep["known_words"] = sum(w in known_words for w in ws) / max(len(ws), 1)
    return rep


def format_report(name: str, rep: dict) -> str:
    keys = ["two_lines", "shape_4_3", "feet_ok", "venba_ok", "tamil_only",
            "exact_copies", "copied_4plus_words", "known_words"]
    cells = [f"{k} {rep[k]*100:5.1f}%" for k in keys if k in rep]
    return f"{name:<28} n={rep['n']:<4} " + " | ".join(cells)
