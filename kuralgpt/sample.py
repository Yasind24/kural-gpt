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
    """Ask the model for n kurals on a chapter theme, e.g. "கல்வி" (learning)."""
    return [t.strip() for t in generate_text(model, tok, format_kural(chapter), n=n, **kw)]
