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


def meter_score_fn(tok, chapters: list[str], n: int = 8, max_new_tokens: int = 50,
                   temperature: float = 0.8, seed: int = 0):
    """Build a `score_fn` for `train()`: sample n kurals per chapter and grade them.

    Score = 0.2 * two lines + 0.3 * 4+3 shape + 0.5 * venba feet OK, so early
    progress on the shape counts before any sample passes the full venba check.
    Use *training* chapters here and keep the held-out ones for the final exam.
    """
    from .meter import score

    def fn(model) -> float:
        torch.manual_seed(seed)
        texts = [t for ch in chapters
                 for t in write_kurals(model, tok, ch, n=n, temperature=temperature,
                                       max_new_tokens=max_new_tokens)]
        r = score(texts)
        return 0.2 * r["two_lines"] + 0.3 * r["shape_4_3"] + 0.5 * r["venba_ok"]

    return fn
