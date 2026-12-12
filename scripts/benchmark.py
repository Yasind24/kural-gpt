"""Benchmark kural-gpt against reference models (CPU is enough, ~10-20 min).

    python scripts/benchmark.py --ckpt checkpoints/kural_finetuned.pt --ckpt checkpoints/pretrained.pt \
        --tokenizer data/tokenizer.json --out results/benchmark.json


1. compose: one couplet per KuralBench chapter theme (133), scored by
   - kuralgpt.meter (venba_ok simple, venba_strict with thalai), copy checks
   - KuralBench's own compose scorer (tamil + shape + metre + original)
2. loss per character on venba5k poems (non-kural venbas; no model trained on them),
   which is fair across different tokenizers.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

KB_COMMIT = "dfef18b2ac262413ef46c4636ca4e6576a634d10"
KB_DIR = "/tmp/kural-bench"
torch.set_num_threads(max(1, os.cpu_count() or 1))


def ensure_kuralbench():
    if not os.path.isdir(KB_DIR):
        subprocess.run(["git", "clone", "-q", "https://github.com/Kural-Bench/kural-bench", KB_DIR], check=True)
        subprocess.run(["git", "-C", KB_DIR, "checkout", "-q", KB_COMMIT], check=True)
    if KB_DIR not in sys.path:
        sys.path.insert(0, KB_DIR)


def themes():
    ensure_kuralbench()
    rows = [json.loads(l) for l in open(f"{KB_DIR}/data/dev/compose.jsonl")]
    return [r["prompt"].split(": ", 1)[1].strip() for r in rows]


def real_kurals():
    ensure_kuralbench()
    return ["\n".join(json.loads(l)["lines_ta"]) for l in open(f"{KB_DIR}/source/kurals.jsonl")]


def _chars(text, scored, total):
    """Characters of the ORIGINAL text covered by the scored tokens.

    Counting decoded characters instead would flatter tokenizers whose decode adds spaces.
    """
    return len(text) if scored >= total else len(text) * scored / max(total, 1)


# ---------------------------------------------------------------- models
class KuralGPT:
    name = "kural-gpt"

    def __init__(self, ckpt, tok_path="data/tokenizer.json"):
        from kuralgpt.model import GPT, GPTConfig
        from tokenizers import Tokenizer
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.model = GPT(GPTConfig(**ck["config"]))
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.tok = Tokenizer.from_file(tok_path)
        self.block = self.model.cfg.block_size
        self.n_params = sum(p.numel() for p in self.model.parameters())

    decoder = None  # set to a kuralgpt.sample.KuralDecoder for constrained decoding

    def compose(self, theme, seed):
        if self.decoder is not None:
            return self.decoder.write(theme, seed=seed)
        from kuralgpt.sample import write_kurals
        torch.manual_seed(seed)
        return write_kurals(self.model, self.tok, theme, n=1, max_new_tokens=50)[0]

    @torch.no_grad()
    def nll(self, text):
        from kuralgpt.data import EOT
        ctx = self.tok.encode(EOT).ids
        ids = self.tok.encode(text).ids
        x = torch.tensor([(ctx + ids)[: self.block]])
        logits, _ = self.model(x)
        lp = torch.log_softmax(logits[0, :-1].float(), -1)
        tgt = x[0, 1:]
        tok_lp = lp.gather(1, tgt[:, None])[:, 0][len(ctx) - 1:]
        return -tok_lp.sum().item(), _chars(text, x.shape[1] - len(ctx), len(ids)), self.tok.decode(ids) == text


class HFCausal:
    def __init__(self, repo, name):
        from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
        from huggingface_hub import hf_hub_download
        self.name = name
        self.model = AutoModelForCausalLM.from_pretrained(repo).eval()
        self.tok = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(repo, "tokenizer.json"),
                                           bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>")
        self.block = self.model.config.n_positions
        self.n_params = sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def sample(self, prompt="", seed=0, max_new_tokens=60):
        torch.manual_seed(seed)
        ids = [self.tok.bos_token_id] + self.tok.encode(prompt, add_special_tokens=False)
        out = self.model.generate(torch.tensor([ids]), do_sample=True, temperature=0.8, top_k=50,
                                  max_new_tokens=max_new_tokens, eos_token_id=self.tok.eos_token_id,
                                  pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0][len(ids):], skip_special_tokens=True)

    def compose(self, theme, seed):
        # This model takes no theme; we sample unconditionally and keep the first two lines.
        txt = self.sample("", seed)
        lines = [l.strip() for l in txt.split("\n") if l.strip()]
        return "\n".join(lines[:2])

    @torch.no_grad()
    def nll(self, text):
        ids = self.tok.encode(text, add_special_tokens=False)
        x = torch.tensor([([self.tok.bos_token_id] + ids)[: self.block]])
        logits = self.model(x).logits
        lp = torch.log_softmax(logits[0, :-1].float(), -1)
        nll = -lp.gather(1, x[0, 1:, None])[:, 0].sum().item()
        return nll, _chars(text, x.shape[1] - 1, len(ids)), self.tok.decode(ids, skip_special_tokens=True) == text


class KuralLLM:
    name = "Kural-LLM (mogesh2004)"

    def __init__(self, repo="mogesh2004/Kural-LLM"):
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        from kural_llm_model import GPTConfig, MiniGPT
        ck = torch.load(hf_hub_download(repo, "pytorch_model.bin"), map_location="cpu", weights_only=True)
        sd = ck.get("model") or ck.get("model_state_dict") or ck if isinstance(ck, dict) else ck
        sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
        V, C = sd["token_embedding.weight"].shape
        T = sd["position_embedding.weight"].shape[0]
        L = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
        H = json.load(open(hf_hub_download(repo, "config.json"))).get("n_heads", 12)
        if C % H:
            H = C // 64
        self.model = MiniGPT(GPTConfig(vocab_size=V, context_length=T, n_embd=C, n_heads=H, n_layers=L, dropout=0.0))
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        self.load_note = {"missing": missing, "unexpected": unexpected, "V": V, "C": C, "L": L, "H": H, "T": T}
        self.model.eval()
        self.tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
        self.block = T
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def _logits(self, x):
        out = self.model(x)
        return out[0] if isinstance(out, tuple) else out

    @torch.no_grad()
    def nll(self, text):
        ids = self.tok.encode(text).ids
        bos = self.tok.token_to_id("[BOS]")
        x = torch.tensor([([bos] + ids)[: self.block]])
        lp = torch.log_softmax(self._logits(x)[0, :-1].float(), -1)
        nll = -lp.gather(1, x[0, 1:, None])[:, 0].sum().item()
        return nll, _chars(text, x.shape[1] - 1, len(ids)), self.tok.decode(ids) == text

    def compose(self, theme, seed):
        return None  # general Tamil model, not trained to write kurals


class LoadedHF:
    """Wrap an already-loaded HF causal LM (e.g. Agaram 4-bit + LoRA) for run().

    compose_fn(theme, seed) -> couplet text, or None to skip the compose task.
    """

    def __init__(self, model, tok, name, compose_fn=None, prefix=None, context=512):
        self.model, self.tok, self.name, self.compose_fn = model, tok, name, compose_fn
        self.prefix = self.tok.eos_token if prefix is None else prefix
        self.block = context
        self.n_params = sum(p.numel() for p in model.parameters())

    def compose(self, theme, seed):
        return self.compose_fn(theme, seed) if self.compose_fn else None

    @torch.no_grad()
    def nll(self, text):
        dev = next(self.model.parameters()).device
        ctx = self.tok.encode(self.prefix, add_special_tokens=False)
        ids = self.tok.encode(text, add_special_tokens=False)
        x = torch.tensor([(ctx + ids)[: self.block]], device=dev)
        lp = torch.log_softmax(self.model(input_ids=x).logits[0, :-1].float(), -1)
        tok_lp = lp.gather(1, x[0, 1:, None])[:, 0][len(ctx) - 1:]
        return -tok_lp.sum().item(), _chars(text, x.shape[1] - len(ctx), len(ids)), \
            self.tok.decode(ids) == text


# ---------------------------------------------------------------- data
def venba5k_poems(n=500):
    from huggingface_hub import hf_hub_download
    raw = open(hf_hub_download("RajuKandasamy/venba5k", "venba.csv", repo_type="dataset"), encoding="utf-8").read()
    rows = list(csv.reader(io.StringIO(raw)))
    poems = []
    for r in rows:
        cell = r[0] if r else ""
        m = re.search(r"பாடல்:\s*\n(.*?)\n\s*(குறிப்புரை|பதவுரை|விளக்கம்)", cell, re.S)
        if not m:
            continue
        lines = [l.strip() for l in m.group(1).split("\n") if l.strip()]
        if 2 <= len(lines) <= 6:
            poems.append("\n".join(lines))
    return poems[:n], len(poems)


# ---------------------------------------------------------------- run
def run(models, n_poems=500, log=print):
    ensure_kuralbench()
    from kuralbench.score import venba_parts
    from kuralgpt import meter
    th, real = themes(), real_kurals()
    poems, total_poems = venba5k_poems(n_poems)
    out = {"kuralbench_commit": KB_COMMIT, "n_themes": len(th), "venba5k_poems_used": len(poems),
           "venba5k_poems_parsed": total_poems, "models": {}}
    for m in models:
        t0 = time.time()
        res = {"params": m.n_params}
        if hasattr(m, "load_note"):
            res["load_note"] = {k: (list(v)[:5] if isinstance(v, list) else v) for k, v in m.load_note.items()}
        nll = chars = rt = 0
        for p in poems:
            a, b, ok = m.nll(p)
            nll += a; chars += b; rt += ok
        res["venba5k_nats_per_char"] = nll / max(chars, 1)
        res["venba5k_bits_per_char"] = nll / max(chars, 1) / math.log(2)
        res["venba5k_roundtrip_ok"] = rt / max(len(poems), 1)
        log(f"{m.name}: loss/char done in {time.time()-t0:.0f}s")
        samples = [m.compose(t, seed=i) for i, t in enumerate(th)]
        if samples[0] is not None:
            rep = meter.score(samples, real_texts=real)
            rep.pop("shapes", None)
            grams = meter.build_ngrams(real)
            ws = [[w.strip(meter._PUNCT) for ln in meter.check(x).words for w in ln] for x in samples]
            rep["copied_3plus_words"] = sum(meter.longest_shared_run(w, grams) >= 3 for w in ws) / len(ws)
            rep["repeated_words"] = sum(len(set(w)) < len(w) for w in ws) / len(ws)
            parts = [venba_parts(s) for s in samples]
            kb = {k: sum(p[k] for p in parts) / len(parts) for k in ("tamil", "shape", "metre", "original")}
            kb["compose_score"] = sum(all(p.values()) for p in parts) / len(parts)
            res["meter"] = rep
            res["kuralbench_compose"] = kb
            res["novel_and_strict"] = sum(c.venba_strict and p["original"] for c, p in
                                          zip((meter.check(s) for s in samples), parts)) / len(samples)
            res["samples"] = samples
        res["seconds"] = time.time() - t0
        out["models"][m.name] = res
        log(f"{m.name}: done in {res['seconds']:.0f}s")
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--refs", default="slm,kural-llm", help="comma list: slm, kural-llm, or none")
    ap.add_argument("--poems", type=int, default=500)
    ap.add_argument("--out", default="results/benchmark.json")
    ap.add_argument("--constrained", action="store_true",
                    help="also score each checkpoint with KuralDecoder (form-constrained decoding)")
    ap.add_argument("--tries", type=int, default=24, help="samples per word for --constrained")
    ap.add_argument("--best-of", type=int, default=1, help="with --constrained: write N, keep the most likely valid one")
    a = ap.parse_args()
    models = []
    for ck in a.ckpt:
        m = KuralGPT(ck, a.tokenizer)
        m.name = "kural-gpt " + os.path.basename(ck)
        models.append(m)
        if a.constrained:
            from functools import partial
            from kuralgpt.sample import KuralDecoder
            c = KuralGPT(ck, a.tokenizer)
            c.name = m.name + " + constrained"
            dec = KuralDecoder(c.model, c.tok, real_texts=real_kurals())
            if a.best_of > 1:
                c.name += f" best-of-{a.best_of}"
                dec.write = partial(dec.write_best, n=a.best_of, tries=a.tries)
            else:
                dec.write = partial(dec.write, tries=a.tries)
            c.decoder = dec
            models.append(c)
    refs = a.refs.split(",")
    if "slm" in refs:
        models.append(HFCausal("thekarthikeyansekar/thirukkural-multilingual-slm", "thirukkural-multilingual-slm"))
    if "kural-llm" in refs:
        models.append(KuralLLM())
    res = run(models, n_poems=a.poems)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    for name, r in res["models"].items():
        kb = r.get("kuralbench_compose", {})
        mt = r.get("meter", {})
        print(f"{name:<34} params {r['params']/1e6:5.1f}M  bits/char {r['venba5k_bits_per_char']:.3f}  "
              f"roundtrip {r['venba5k_roundtrip_ok']:.2f}  "
              + (f"strict {mt['venba_strict']:.2f}  KB compose {kb['compose_score']:.2f}  "
                 f"KB metre {kb['metre']:.2f}  exact copies {mt['exact_copies']:.2f}" if kb else "(no compose)"))
