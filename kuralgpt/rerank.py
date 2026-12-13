"""Best-of-N with a judge: write many valid kurals per theme, keep the one that means most.

No retraining. For each theme:
  1. the constrained decoder writes N couplets (all in kural venba form by construction);
  2. filters drop any that fail the strict meter, copy 3+ consecutive words of a real kural,
     or borrow a line from any classical poem (`kuralgpt.verse.VerseIndex`);
  3. the judge (`kuralgpt.judge.Judge`) scores the survivors side by side for meaning, and
     the best one is kept. Ties go to the couplet the model itself finds more likely.

`pick_likeliest` is the same pipeline with step 3 replaced by "lowest loss", so the two can
be compared on the very same candidates: the gap is what the judge adds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .meter import _PUNCT, build_ngrams, check, longest_shared_run


@dataclass
class Candidate:
    text: str
    nll: float = 0.0
    strict: bool = False
    copy3: bool = False                  # 3+ consecutive words of a real kural
    borrowed: list = field(default_factory=list)   # [(source, score)] lines lifted from a poem
    judge: dict | None = None

    @property
    def clean(self) -> bool:
        return self.strict and not self.copy3 and not self.borrowed

    def to_dict(self):
        return asdict(self)


class Checker:
    def __init__(self, real_kurals: list[str], verse_index=None, threshold: float = 0.6):
        self.grams = build_ngrams(real_kurals, max_n=3)
        self.idx, self.threshold = verse_index, threshold

    def words(self, text):
        return [w.strip(_PUNCT) for ln in check(text).words for w in ln]

    def annotate(self, text: str, nll: float = 0.0) -> Candidate:
        c = Candidate(text=text, nll=nll, strict=check(text).venba_strict)
        c.copy3 = longest_shared_run(self.words(text), self.grams) >= 3
        if self.idx is not None:
            c.borrowed = [(m.source, round(m.score, 2)) for m in self.idx.borrowed(text, self.threshold)]
        return c


def _pool(cands: list[Candidate], wide: bool) -> list[Candidate]:
    ok = (lambda c: c.clean) if wide else (lambda c: c.strict and not c.copy3)
    return ([c for c in cands if ok(c)] or [c for c in cands if c.strict and not c.copy3]
            or [c for c in cands if c.strict] or cands)


def pick_likeliest(cands: list[Candidate], wide: bool = False) -> Candidate:
    """write_best's rule (valid and not copying, then lowest loss). wide=True also drops borrowed lines."""
    return min(_pool(cands, wide), key=lambda c: c.nll)


def pick_judged(theme: str, cands: list[Candidate], judge, max_judged: int = 24) -> Candidate:
    """Judge the clean candidates side by side and keep the most coherent one."""
    pool = sorted(_pool(cands, wide=True), key=lambda c: c.nll)[:max_judged]
    uniq = list({c.text.strip(): c for c in pool}.values())
    if len(uniq) == 1:
        return uniq[0]
    scores = judge.rank(theme, [c.text for c in uniq])
    for c, s in zip(uniq, scores):
        c.judge = s
    # a line the judge recognises from a known poem is a copy our index missed: rank it last
    return max(uniq, key=lambda c: (not c.judge["source"], c.judge["coherence"], -c.nll))


def evaluate(samples: list[str], themes: list[str], checker: Checker, judge=None) -> dict:
    """Form, copying and (with a judge) meaning, for one couplet per theme."""
    from kuralbench.score import venba_parts   # KuralBench must be on sys.path (benchmark.ensure_kuralbench)
    from .judge import summarise
    cands = [checker.annotate(s) for s in samples]
    parts = [venba_parts(s) for s in samples]
    n = len(samples)
    out = {
        "n": n,
        "kuralbench_compose": sum(all(p.values()) for p in parts) / n,
        "strict": sum(c.strict for c in cands) / n,
        "copies_3plus_kural_words": sum(c.copy3 for c in cands) / n,
        "borrowed_line_kural": sum(any(s == "Thirukkural" for s, _ in c.borrowed) for c in cands) / n,
        "borrowed_line_other_poem": sum(any(s != "Thirukkural" for s, _ in c.borrowed) for c in cands) / n,
        "compose_and_no_borrowed_line": sum(all(p.values()) and not c.borrowed
                                            for p, c in zip(parts, cands)) / n,
    }
    if judge is not None:
        scores = judge.score(list(zip(themes, samples)))
        out["judge"] = summarise(scores)
        out["judge_scores"] = scores
    return out


def evaluate_many(systems: dict[str, list[str]], themes: list[str], checker: Checker, judge=None) -> dict:
    """evaluate() for several systems, with the judge seeing every system's couplet for a theme
    in the same request (shuffled), so all systems are scored on the same scale."""
    from .judge import summarise
    out = {name: evaluate(s, themes, checker) for name, s in systems.items()}
    if judge is not None:
        names = list(systems)
        items = [(t, systems[n][i]) for i, t in enumerate(themes) for n in names]
        scores = judge.score(items)
        for k, n in enumerate(names):
            mine = scores[k::len(names)]
            out[n]["judge"] = summarise(mine)
            out[n]["judge_scores"] = mine
    return out
