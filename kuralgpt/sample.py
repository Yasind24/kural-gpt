"""Helpers to turn a trained model into couplets."""

from __future__ import annotations

import torch

from .data import EOT, format_kural


def generate_text(model, tok, prompt: str, max_new_tokens: int = 60, temperature: float = 0.8,
                  top_k: int | None = 50, n: int = 1, device: str | None = None) -> list[str]:
    """Continue `prompt` n times and return only the newly generated text."""
    device = device or next(model.parameters()).device
    model.eval()
    ids = tok.encode(prompt).ids
    x = torch.tensor([ids] * n, dtype=torch.long, device=device)
    eot = tok.token_to_id(EOT)
    out = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k, stop_token=eot)
    texts = []
    for row in out.tolist():
        new = row[len(ids):]
        if eot in new:
            new = new[:new.index(eot)]
        texts.append(tok.decode(new))
    return texts


def write_kurals(model, tok, chapter: str, n: int = 5, **kw) -> list[str]:
    """Ask the model for n kurals on a chapter theme, e.g. "கல்வி" (learning).

    The prompt starts with <|endoftext|> because in training every header follows
    the end of the previous kural; a prompt that starts cold is a context the
    fine-tuned model has never seen.
    """
    return [t.strip() for t in generate_text(model, tok, EOT + format_kural(chapter), n=n, **kw)]


def meter_score_fn(tok, chapters: list[str], real_texts: list[str] | None = None, n: int = 8,
                   max_new_tokens: int = 50, temperature: float = 0.8, seed: int = 0,
                   max_copy_run: int = 3):
    """Build a `score_fn` for `train()`: sample n kurals per chapter and grade them.

    Each sample earns 0.2 for two lines + 0.3 for the 4+3 shape + 0.5 if every
    venba foot is legal, so early progress on the shape counts before any sample
    passes the full check. The score is the mean over samples.

    With `real_texts`, a sample that shares more than `max_copy_run` consecutive
    words with a real kural earns 0. Without this, the best "meter score" is
    simply reciting memorised kurals (our second run: 83% venba OK, 79% copies).
    Use *training* chapters here and keep the held-out ones for the final exam.
    """
    from .meter import _PUNCT, build_ngrams, check, longest_shared_run

    grams = build_ngrams(real_texts) if real_texts else None

    def fn(model) -> float:
        torch.manual_seed(seed)
        texts = [t for ch in chapters
                 for t in write_kurals(model, tok, ch, n=n, temperature=temperature,
                                       max_new_tokens=max_new_tokens)]
        total = 0.0
        for t in texts:
            c = check(t)
            if grams is not None:
                words = [w.strip(_PUNCT) for line in c.words for w in line]
                if longest_shared_run(words, grams) > max_copy_run:
                    continue
            total += 0.2 * c.two_lines + 0.3 * c.shape_4_3 + 0.5 * c.venba_ok
        return total / max(len(texts), 1)

    return fn


# ---------------------------------------------------------------- constrained decoding
import re as _re

# a well-formed Tamil word: vowels, consonants each with at most one sign, aytham
_TAMIL_WORD = _re.compile(r"^(?:[\u0b85-\u0b94]|[\u0b95-\u0bb9][\u0bbe-\u0bcd\u0bd7]?|\u0b83)+$")

class KuralDecoder:
    """Write kurals word by word, so the output always has the kural venba *form*.

    The model still chooses every word. The decoder only:
      1. fixes the layout: 4 words, a line break, 3 words, end of text;
      2. rejects a sampled word (and samples again) when it breaks the meter: an
         illegal foot, or a broken வெண்டளை link with the word before it;
      3. rejects repeated words and punctuation before the last word;
      4. optionally rejects words that would copy 3+ consecutive words of a real kural.

    `write_best` writes several and keeps the valid one the model finds most likely,
    a cheap way to favour fluent text over merely metrical text.

    If no acceptable word turns up among the `tries` samples, it keeps the best-scoring
    attempt (legal foot first), so the result can still fail the strict check.
    For each foot it samples `tries` candidate words in one batch and keeps the first
    with the best score (the same idea as the yaappu project's constrained decoder,
    done by sampling and filtering instead of masking).
    """

    def __init__(self, model, tok, real_texts: list[str] | None = None, max_word_tokens: int = 8):
        from .meter import _PUNCT, build_ngrams
        self.model, self.tok = model, tok
        self.eot = tok.token_to_id(EOT)
        self.nl = tok.token_to_id("\n")
        vocab = tok.get_vocab()
        V = model.cfg.vocab_size
        starts = torch.zeros(V, dtype=torch.bool)
        bad = torch.zeros(V, dtype=torch.bool)   # tokens that can never be part of a Tamil word
        for s, i in vocab.items():
            if i >= V:
                continue
            if s.startswith("▁"):
                starts[i] = True
            if s in (EOT, "<|pad|>", "\n") or any(c.isascii() and c.isalnum() for c in s):
                bad[i] = True
        self.starts, self.bad = starts, bad
        self.max_word_tokens = max_word_tokens
        self.grams = build_ngrams(real_texts, max_n=3) if real_texts else None
        self._punct = _PUNCT

    # --- backend hooks (overridden by kuralgpt.hf_decode.HFKuralDecoder) ---
    def _prompt_ids(self, chapter: str) -> list[int]:
        return self.tok.encode(EOT + format_kural(chapter)).ids

    def _encode(self, text: str) -> list[int]:
        return self.tok.encode(text).ids

    def _context(self) -> int:
        return self.model.cfg.block_size

    def _forward(self, x):
        logits, _ = self.model(x)
        return logits

    @torch.no_grad()
    def _logits(self, ids):
        device = next(self.model.parameters()).device
        x = torch.tensor([ids[-self._context():]], device=device)
        return self._forward(x)[0, -1].float().cpu()

    def _sample(self, logits, mask_out, temperature, top_k):
        logits = logits.clone()
        logits[mask_out] = -float("inf")
        logits = logits / max(temperature, 1e-5)
        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.numel()))
            logits[logits < v[-1]] = -float("inf")
        return int(torch.multinomial(torch.softmax(logits, -1), 1))

    def _next_tokens(self, logits, j, line_start, temperature, top_k):
        """Mask and sample one token per row for position j of a word."""
        if j == 0:
            # first token: after a space it must start a word ("▁"/"Ġ"); at a line start it must not
            mask = self.bad | (self.starts if line_start else ~self.starts)
        else:
            mask = self.bad & ~self._enders()   # continue the word, or end it (space / newline / EOT)
        logits[:, mask] = -float("inf")
        logits = logits / max(temperature, 1e-5)
        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1)
            logits[logits < v[:, -1:]] = -float("inf")
        return torch.multinomial(torch.softmax(logits, -1), 1)[:, 0]

    def _collect(self, rows, done, nxt, j):
        for r, t in enumerate(nxt.tolist()):
            if done[r]:
                continue
            if j > 0 and (self.starts[t] or t in (self.nl, self.eot)):
                done[r] = True
            else:
                rows[r].append(t)

    @torch.no_grad()
    def _candidates(self, ids, line_start, k, temperature, top_k):
        """Sample k candidate next words in one batch. Returns [(token ids, word string)]."""
        device = next(self.model.parameters()).device
        rows = [[] for _ in range(k)]
        done = [False] * k
        x = torch.tensor([ids] * k, device=device)
        for j in range(self.max_word_tokens):
            logits = self._forward(x[:, -self._context():])[:, -1].float().cpu()
            nxt = self._next_tokens(logits, j, line_start, temperature, top_k)
            self._collect(rows, done, nxt, j)
            if all(done):
                break
            x = torch.cat([x, nxt[:, None].to(device)], dim=1)   # finished rows carry junk we ignore
        return [(r, self.tok.decode(r).strip()) for r in rows]

    def _enders(self):
        m = torch.zeros_like(self.bad)
        m[self.eot] = True
        m[self.nl] = True
        return m

    def write(self, chapter: str, temperature: float = 0.8, top_k: int | None = 50, tries: int = 24,
              seed: int | None = None, avoid_copies: bool = True) -> str:
        """One kural. `tries` candidate words are sampled (in one batch) for each of the 7 feet."""
        if seed is not None:
            torch.manual_seed(seed)
        ids = self._prompt_ids(chapter)
        words: list[str] = []
        for pos in range(7):
            cands = [c for c in self._candidates(ids, pos in (0, 4), tries, temperature, top_k) if c[1]]
            if not cands:
                cands = self._candidates(ids, pos in (0, 4), tries, temperature, top_k)
            # keep the first candidate with the best score: the model's own order breaks ties
            toks, w = max(cands, key=lambda c: self._score(words, c[1], pos, avoid_copies))
            words.append(w)
            ids = ids + toks
            if pos == 3:
                ids.append(self.nl)
            elif pos == 6:
                ids.append(self.eot)
            # otherwise the next word's first token carries the space
        return " ".join(words[:4]) + "\n" + " ".join(words[4:])

    def _score(self, words, w, pos, avoid_copies):
        """3 = foot ok, link ok and no 3-word copy; 2 = foot+link ok; 1 = foot ok; 0 = bad foot; -1 = not a Tamil word."""
        from .meter import foot_ok, link_ok, scan
        core = w.rstrip(self._punct)
        if not _TAMIL_WORD.match(core) or core[1:2] == "\u0bcd":
            return -1
        if core in {x.rstrip(self._punct) for x in words}:
            return -1                      # no repeated words
        if pos != 6 and core != w:
            return -1                      # punctuation only after the last word
        seq = words + [w]
        A = scan(seq)            # elision on the previous word depends on this one
        a_prev_ok = True
        if words:
            a_prev_ok = foot_ok(words[-1], False, A[-2]) and link_ok(A[-2], A[-1])
        if not foot_ok(w, pos == 6, A[-1]) or not a_prev_ok:
            return 0 if not foot_ok(w, pos == 6, A[-1]) else 1
        if avoid_copies and self.grams is not None and len(seq) >= 3:
            clean = [x.strip(self._punct) for x in seq[-3:]]
            if tuple(clean) in self.grams.get(3, set()):
                return 2                   # would copy 3+ consecutive words of a real kural

        return 3

    @torch.no_grad()
    def nll_per_token(self, chapter: str, text: str) -> float:
        """Mean negative log-likelihood of `text` as the model's answer to `chapter`."""
        prompt = self._prompt_ids(chapter)
        body = self._encode(text) + [self.eot]
        ids = (prompt + body)[-self._context():]
        device = next(self.model.parameters()).device
        x = torch.tensor([ids], device=device)
        logits = self._forward(x)
        lp = torch.log_softmax(logits[0, :-1].float(), -1).gather(1, x[0, 1:, None])[:, 0]
        return -lp[-len(body):].mean().item()

    def write_best(self, chapter: str, n: int = 4, seed: int | None = None, **kw) -> str:
        """Write n kurals and keep the most likely one that scans and copies no 3-word run."""
        from .meter import check, longest_shared_run
        if seed is not None:
            torch.manual_seed(seed)
        # call the class method: benchmark.py may replace the instance's `write` with this one
        cands = [KuralDecoder.write(self, chapter, **kw) for _ in range(n)]

        def copies(c):
            if self.grams is None:
                return False
            ws = [w.strip(self._punct) for ln in check(c).words for w in ln]
            return longest_shared_run(ws, self.grams) >= 3

        pool = ([c for c in cands if check(c).venba_strict and not copies(c)]
                or [c for c in cands if check(c).venba_strict] or cands)
        return min(pool, key=lambda c: self.nll_per_token(chapter, c))
