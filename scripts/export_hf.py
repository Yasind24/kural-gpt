"""Convert a kural-gpt checkpoint into a standard Hugging Face GPT-2 model folder.

Our GPT is nanoGPT-shaped, so it maps exactly onto transformers' GPT2LMHeadModel:
no-bias layers become zero biases, exact GELU becomes activation "gelu", and the
tied embedding stays tied. The script checks that both models give the same logits.

    python scripts/export_hf.py checkpoints/kural_finetuned.pt data/tokenizer.json out/kural-gpt

Then anyone can run:
    AutoModelForCausalLM.from_pretrained("<repo>"), AutoTokenizer.from_pretrained("<repo>")
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kuralgpt.data import EOT  # noqa: E402
from kuralgpt.model import GPT, GPTConfig  # noqa: E402


def to_hf(model: GPT):
    from transformers import GPT2Config, GPT2LMHeadModel
    c = model.cfg
    hf_cfg = GPT2Config(vocab_size=c.vocab_size, n_positions=c.block_size, n_embd=c.n_embd,
                        n_layer=c.n_layer, n_head=c.n_head, activation_function="gelu",
                        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, layer_norm_epsilon=1e-5,
                        tie_word_embeddings=True, bos_token_id=0, eos_token_id=0)
    hf = GPT2LMHeadModel(hf_cfg)
    sd = model.state_dict()
    new = {"transformer.wte.weight": sd["tok_emb.weight"], "transformer.wpe.weight": sd["pos_emb.weight"],
           "transformer.ln_f.weight": sd["ln_f.weight"], "lm_head.weight": sd["tok_emb.weight"]}
    C = c.n_embd

    def lin(dst, src, n_out):  # HF GPT-2 uses Conv1D: weight is (in, out)
        new[dst + ".weight"] = sd[src + ".weight"].t().contiguous()
        new[dst + ".bias"] = sd.get(src + ".bias", torch.zeros(n_out))

    for i in range(c.n_layer):
        p, h = f"blocks.{i}.", f"transformer.h.{i}."
        for ln in ("ln1", "ln2"):
            new[h + ("ln_1" if ln == "ln1" else "ln_2") + ".weight"] = sd[p + ln + ".weight"]
        lin(h + "attn.c_attn", p + "attn.qkv", 3 * C)
        lin(h + "attn.c_proj", p + "attn.proj", C)
        lin(h + "mlp.c_fc", p + "mlp.fc", 4 * C)
        lin(h + "mlp.c_proj", p + "mlp.proj", C)
    for k, v in hf.state_dict().items():  # zero biases for LayerNorms (ours have none)
        if k not in new and k.endswith(".bias"):
            new[k] = torch.zeros_like(v)
    missing, unexpected = hf.load_state_dict(new, strict=False)
    missing = [m for m in missing if not m.endswith(".attn.bias") and not m.endswith("masked_bias")]
    assert not missing and not unexpected, (missing, unexpected)
    hf.eval()
    return hf


def check_same(model: GPT, hf, vocab: int, block: int):
    model.eval()
    x = torch.randint(0, vocab, (2, min(64, block)))
    with torch.no_grad():
        a, _ = model(x)
        b = hf(x).logits
    err = (a - b).abs().max().item()
    assert err < 1e-3, f"logits differ by {err}"
    return err


def export(ckpt: str, tok_path: str, out: str):
    from transformers import PreTrainedTokenizerFast
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    hf = to_hf(model)
    err = check_same(model, hf, model.cfg.vocab_size, model.cfg.block_size)
    eot_id = None
    tok = PreTrainedTokenizerFast(tokenizer_file=tok_path, eos_token=EOT, bos_token=EOT)
    eot_id = tok.convert_tokens_to_ids(EOT)
    hf.config.bos_token_id = hf.config.eos_token_id = eot_id
    hf.generation_config.bos_token_id = hf.generation_config.eos_token_id = eot_id
    hf.generation_config.pad_token_id = eot_id
    hf.save_pretrained(out)
    tok.save_pretrained(out)
    # transformers 5 writes tokenizer_class "TokenizersBackend", which transformers 4 can't load
    cfg_path = os.path.join(out, "tokenizer_config.json")
    import json
    cfg = json.load(open(cfg_path))
    cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
    json.dump(cfg, open(cfg_path, "w"), ensure_ascii=False, indent=2)
    print(f"saved {out} (max logit diff {err:.2e}, {sum(p.numel() for p in hf.parameters())/1e6:.1f}M params)")


if __name__ == "__main__":
    export(*sys.argv[1:4])
