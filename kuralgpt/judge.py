"""An LLM judge for what the meter exam can't see: does the couplet *mean* something?

The meter checks form and the copy checks catch recital. Neither can tell a coherent new
couplet from a metrical string of kural-flavoured phrases. Here a large model reads each
couplet and scores, 1 to 5:

  on_theme   does it speak to the chapter theme it was written for?
  grammar    are the word forms and their agreement valid (literary) Tamil?
  sense      does it make one clear point, with the two lines connected?

`coherence` is the mean of the three. The judge also writes a one-line English gloss (if it
can't, that's a finding) and names a source if it recognises a line from a known poem.

Several couplets go in one request, shuffled and labelled A, B, C, ..., so the judge
compares them side by side and position doesn't decide the winner. Any function
`generate(prompt) -> str` works as the backend:

  colab_backend()    Colab's built-in Gemini models (Colab Pro, no API key)
  gemini_backend()   the Gemini API with GEMINI_API_KEY (google-genai)

A judge is a model with its own blind spots, so treat its scores as a ranking signal, and
check it against people: `scripts/rating_sheet.py` builds a blind sheet for Tamil readers.
Don't report coherence from the same judge you reranked with as if it were independent.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from typing import Callable

ASPECTS = ("on_theme", "grammar", "sense")
LABELS = [chr(ord("A") + i) for i in range(26)]

PROMPT = """You are a strict examiner of classical Tamil poetry.

Each item below is a couplet written by a language model in the form of a Thirukkural
(kural venba), on the theme given with it. The meter has already been checked by a program:
judge only the MEANING. Score each item from 1 to 5 on:

- on_theme: does it speak to its theme? (5 = squarely on the theme, 1 = unrelated)
- grammar: are the words real Tamil word forms, correctly inflected and joined, as literary
  Tamil allows? (5 = flawless, 3 = a few odd forms, 1 = mostly broken or invented words)
- sense: does it make one clear point, with the two lines connected?
  (5 = a clear, complete thought worthy of Valluvar, 3 = understandable but vague or flat,
  1 = a string of phrases with no overall meaning)

Be harsh. Most machine-written couplets deserve 1 to 3. Do not reward pleasant-sounding
words that do not add up to a statement.

Also give:
- gloss: the couplet's meaning in one plain English sentence, or "unclear" if it has none.
- source: if any line is (nearly) a line of a poem you know, for example a real kural,
  Naladiyar, or Avvaiyar, name the work; otherwise null.

{items}

Reply with JSON only: a list with one object per item, in any order, each with keys
"id", "on_theme", "grammar", "sense", "gloss", "source".
"""


def build_prompt(items: list[tuple[str, str]], labels: list[str]) -> str:
    blocks = [f"[{lab}] theme: {theme}\n{text.strip()}" for lab, (theme, text) in zip(labels, items)]
    return PROMPT.format(items="\n\n".join(blocks))


def parse_reply(reply: str, labels: list[str]) -> dict[str, dict]:
    """Pull the JSON list out of a reply (tolerates ```json fences and chatter around it)."""
    m = re.search(r"\[.*\]", reply, re.S)
    if not m:
        raise ValueError("no JSON list in judge reply")
    rows = json.loads(m.group(0))
    out = {}
    for r in rows:
        lab = str(r.get("id", "")).strip("[] ").upper()
        if lab not in labels:
            continue
        vals = {}
        for k in ASPECTS:
            v = float(r[k])
            vals[k] = min(5.0, max(1.0, v))
        vals["coherence"] = sum(vals[k] for k in ASPECTS) / len(ASPECTS)
        vals["gloss"] = str(r.get("gloss") or "")
        src = r.get("source")
        vals["source"] = None if src in (None, "", "null", "None") else str(src)
        out[lab] = vals
    missing = [lab for lab in labels if lab not in out]
    if missing:
        raise ValueError(f"judge reply is missing items {missing}")
    return out


class Judge:
    """Scores couplets for meaning. Caches every answer on disk, so a rerun costs nothing."""

    def __init__(self, generate: Callable[[str], str], name: str = "judge",
                 cache_path: str | None = None, batch: int = 12, retries: int = 4, seed: int = 0):
        self.generate, self.name, self.batch, self.retries = generate, name, batch, retries
        self.cache_path = cache_path
        self.rng = random.Random(seed)
        self.cache: dict[str, dict] = {}
        if cache_path and os.path.exists(cache_path):
            for line in open(cache_path, encoding="utf-8"):
                r = json.loads(line)
                self.cache[r["key"]] = r["score"]

    def _key(self, theme: str, text: str, group: tuple) -> str:
        h = hashlib.sha1(json.dumps([self.name, theme, text.strip(), sorted(group)],
                                    ensure_ascii=False).encode()).hexdigest()
        return h[:16]

    def score(self, items: list[tuple[str, str]]) -> list[dict]:
        """Score (theme, couplet) pairs. Items are judged in shuffled groups of `batch`."""
        order = list(range(len(items)))
        results: list[dict | None] = [None] * len(items)
        for s in range(0, len(order), self.batch):
            idx = order[s:s + self.batch]
            group = tuple(items[i][1].strip() for i in idx)
            keys = [self._key(*items[i], group) for i in idx]
            if all(k in self.cache for k in keys):
                for i, k in zip(idx, keys):
                    results[i] = self.cache[k]
                continue
            shuffled = idx[:]
            self.rng.shuffle(shuffled)
            labels = LABELS[:len(shuffled)]
            prompt = build_prompt([items[i] for i in shuffled], labels)
            got = None
            for attempt in range(self.retries):
                try:
                    got = parse_reply(self.generate(prompt), labels)
                    break
                except Exception as e:  # rate limit, bad JSON, ...
                    wait = 5 * 2 ** attempt
                    print(f"judge retry {attempt + 1}/{self.retries} in {wait}s: {str(e)[:120]}")
                    time.sleep(wait)
            if got is None:
                raise RuntimeError("judge failed after retries")
            for lab, i in zip(labels, shuffled):
                k = keys[idx.index(i)]
                self.cache[k] = got[lab]
                results[i] = got[lab]
                if self.cache_path:
                    with open(self.cache_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"key": k, "score": got[lab]}, ensure_ascii=False) + "\n")
        return results  # type: ignore[return-value]

    def rank(self, theme: str, candidates: list[str]) -> list[dict]:
        """Score candidates for one theme side by side (one request when len <= batch)."""
        return self.score([(theme, c) for c in candidates])


def summarise(scores: list[dict]) -> dict:
    n = max(len(scores), 1)
    out = {k: sum(s[k] for s in scores) / n for k in (*ASPECTS, "coherence")}
    out["coherence_4plus"] = sum(s["coherence"] >= 4 for s in scores) / n
    out["unclear_gloss"] = sum(s["gloss"].strip().lower().startswith("unclear") for s in scores) / n
    out["judge_named_source"] = sum(bool(s["source"]) for s in scores) / n
    return out


# ---------------------------------------------------------------- backends
PREFERRED = ("gemini-3-pro", "gemini-2.5-pro", "gemini-3-flash", "gemini-2.5-flash", "gemini-2.0-flash")


def _pick(models: list[str], prefer: str | None) -> str:
    if prefer:
        hit = [m for m in models if prefer in m]
        if "lite" not in prefer:          # "flash" means Flash, not Flash-Lite
            hit = [m for m in hit if "lite" not in m] or hit
        if hit:
            return sorted(hit, key=lambda m: ("preview" in m, m))[0] if len(hit) > 1 else hit[0]
    for p in PREFERRED:
        hit = [m for m in models if p in m and "lite" not in m]
        if hit:
            return hit[0]
    return models[0]


def colab_backend(prefer: str | None = None) -> tuple[Callable[[str], str], str]:
    """Colab's built-in model library (Colab Pro / Pro+). Returns (generate, model name)."""
    from google.colab import ai  # type: ignore
    models = [str(m) for m in ai.list_models()]
    name = _pick(models, prefer)
    return (lambda p: ai.generate_text(p, model_name=name)), name


def gemini_backend(model: str = "gemini-2.5-pro") -> tuple[Callable[[str], str], str]:
    """The Gemini API (pip install google-genai; GEMINI_API_KEY in the environment)."""
    from google import genai  # type: ignore
    client = genai.Client()

    def gen(p):
        return client.models.generate_content(model=model, contents=p,
                                              config={"temperature": 0.0}).text
    return gen, model
