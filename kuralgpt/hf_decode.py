"""KuralDecoder for any Hugging Face causal LM with a byte-level BPE tokenizer (e.g. Agaram 2.5B).

Byte-level BPE marks a leading space with "Ġ" and a newline with "Ċ" in token strings, so
we can tell, per token, whether it starts a new word, without decoding partial UTF-8 bytes.
"""
from __future__ import annotations

import torch

from .data import format_kural
from .sample import KuralDecoder


class HFKuralDecoder(KuralDecoder):
    def __init__(self, model, tok, real_texts=None, max_word_tokens: int = 12, prompt_fn=None,
                 stop_token: str | None = None):
        from .meter import _PUNCT, build_ngrams
        self.model, self.tok = model, tok
        self.max_word_tokens = max_word_tokens
        self.grams = build_ngrams(real_texts, max_n=3) if real_texts else None
        self._punct = _PUNCT
        stop = stop_token or tok.eos_token
        self.eot = tok.convert_tokens_to_ids(stop)
        nl = tok.encode("\n", add_special_tokens=False)
        assert len(nl) == 1, "expected a single newline token"
        self.nl = nl[0]
        # default prompt: the same chapter-header format our model was fine-tuned on
        self.prompt_fn = prompt_fn or (lambda ch: stop + format_kural(ch))
        V = model.get_output_embeddings().weight.shape[0]
        starts = torch.zeros(V, dtype=torch.bool)
        bad = torch.ones(V, dtype=torch.bool)
        special = set(tok.all_special_ids)
        for i, t in enumerate(tok.convert_ids_to_tokens(list(range(min(V, len(tok)))))):
            if t is None or i in special:
                continue
            body = t[1:] if t.startswith("Ġ") else t
            if not body or "Ġ" in body or "Ċ" in body or any(c.isascii() and c.isalnum() for c in body):
                continue                      # stays "bad": spaces/newlines inside, or Latin/digits
            bad[i] = False
            starts[i] = t.startswith("Ġ")
        bad[self.eot] = True
        bad[self.nl] = True
        self.starts, self.bad = starts, bad

    def _prompt_ids(self, chapter):
        return self.tok.encode(self.prompt_fn(chapter), add_special_tokens=False)

    def _encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def _context(self):
        return 512

    def _forward(self, x):
        return self.model(input_ids=x).logits

    @torch.no_grad()
    def _candidates(self, ids, line_start, k, temperature, top_k):
        """Same as KuralDecoder._candidates, with a KV cache: the prompt is read once per word
        and each new token costs one position instead of re-reading the whole context."""
        device = next(self.model.parameters()).device
        rows = [[] for _ in range(k)]
        done = [False] * k
        x = torch.tensor([ids[-self._context():]] * k, device=device)
        out = self.model(input_ids=x, use_cache=True)
        for j in range(self.max_word_tokens):
            logits = out.logits[:, -1].float().cpu()
            nxt = self._next_tokens(logits, j, line_start, temperature, top_k)
            self._collect(rows, done, nxt, j)
            if all(done) or j == self.max_word_tokens - 1:
                break
            out = self.model(input_ids=nxt[:, None].to(device), past_key_values=out.past_key_values,
                             use_cache=True)
        return [(r, self.tok.decode(r).strip()) for r in rows]
