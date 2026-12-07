"""The training loop. Deliberately plain: no Trainer class, no magic.

Data lives in a flat array of token ids (uint16, since our vocab < 65,536).
A batch is just B random windows of length T+1 from that array: the first T
tokens are the input and the last T are the targets (shifted by one).
"""

from __future__ import annotations

import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
import torch

from .model import GPT, GPTConfig


@dataclass
class TrainConfig:
    batch_size: int = 64
    max_iters: int = 5000
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 200
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_iters: int = 50
    out_path: str = "checkpoints/model.pt"
    seed: int = 1337


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def encode_to_array(tok, texts, out_path: str | None = None, chunk: int = 2000) -> np.ndarray:
    """Tokenise a list of strings into one uint16 array (optionally cached to .bin)."""
    if out_path and os.path.exists(out_path):
        return np.fromfile(out_path, dtype=np.uint16)
    parts = []   # numpy chunks: a Python list of 50M ints would need ~2 GB of RAM
    for i in range(0, len(texts), chunk):
        ids = [t for enc in tok.encode_batch(texts[i:i + chunk]) for t in enc.ids]
        parts.append(np.array(ids, dtype=np.uint16))
    arr = np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint16)
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        arr.tofile(out_path)
    return arr


def get_batch(data: np.ndarray, block_size: int, batch_size: int, device: str):
    ix = np.random.randint(0, len(data) - block_size - 1, size=batch_size)
    x = torch.from_numpy(np.stack([data[i:i + block_size] for i in ix]).astype(np.int64))
    y = torch.from_numpy(np.stack([data[i + 1:i + 1 + block_size] for i in ix]).astype(np.int64))
    if device == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def lr_at(it: int, tc: TrainConfig) -> float:
    """Linear warmup, then cosine decay down to min_lr."""
    if it < tc.warmup_iters:
        return tc.lr * (it + 1) / tc.warmup_iters
    progress = min(1.0, (it - tc.warmup_iters) / max(1, tc.max_iters - tc.warmup_iters))
    return tc.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (tc.lr - tc.min_lr)


def make_optimizer(model: GPT, tc: TrainConfig, device: str):
    # weight decay on matrices only, not on norms/biases/positional vectors
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [{"params": decay, "weight_decay": tc.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=tc.lr, betas=(0.9, 0.95), fused=(device == "cuda"))


def autocast_ctx(device: str):
    """Mixed precision on GPU: bf16 where supported (A100/L4), else fp16 (T4)."""
    if device != "cuda":
        return nullcontext(), None
    if torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16), None
    return torch.autocast("cuda", dtype=torch.float16), torch.amp.GradScaler("cuda")


@torch.no_grad()
def estimate_loss(model, splits: dict, block_size: int, tc: TrainConfig, device: str, ctx) -> dict:
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(tc.eval_iters)
        for k in range(tc.eval_iters):
            x, y = get_batch(data, block_size, tc.batch_size, device)
            with ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def train(model: GPT, train_data: np.ndarray, val_data: np.ndarray, tc: TrainConfig,
          device: str | None = None, log=print,
          score_fn: Callable[[GPT], float] | None = None) -> dict:
    """Train `model` in place. Returns a history dict you can plot.

    By default the saved checkpoint is the one with the lowest validation loss.
    Pass `score_fn(model) -> float` (higher is better) to pick the checkpoint by
    that score instead, e.g. the share of samples that pass the meter exam.
    Val loss is a poor judge of *form*: on held-out Kural chapters it bottoms out
    after ~100 fine-tuning steps, long before the model has learned 4+3.
    """
    device = device or pick_device()
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    model.to(device).train()
    opt = make_optimizer(model, tc, device)
    ctx, scaler = autocast_ctx(device)
    block = model.cfg.block_size
    hist = {"iter": [], "train": [], "val": [], "lr": [], "score": []}
    best_val = float("inf")
    best_score, best_it = float("-inf"), -1
    t0 = time.time()

    for it in range(tc.max_iters + 1):
        lr = lr_at(it, tc)
        for g in opt.param_groups:
            g["lr"] = lr

        if it % tc.eval_interval == 0 or it == tc.max_iters:
            losses = estimate_loss(model, {"train": train_data, "val": val_data}, block, tc, device, ctx)
            hist["iter"].append(it); hist["train"].append(losses["train"])
            hist["val"].append(losses["val"]); hist["lr"].append(lr)
            msg = (f"iter {it:>5} | train {losses['train']:.3f} | val {losses['val']:.3f} "
                   f"| lr {lr:.2e}")
            if score_fn is None:
                if losses["val"] < best_val:
                    best_val = losses["val"]
                    save_checkpoint(model, tc.out_path, extra={"iter": it, "val_loss": best_val})
            else:
                sc = score_fn(model)
                model.train()
                hist["score"].append(sc)
                msg += f" | score {sc:.3f}"
                if sc > best_score:
                    best_score, best_it, best_val = sc, it, losses["val"]
                    save_checkpoint(model, tc.out_path,
                                    extra={"iter": it, "val_loss": losses["val"], "score": sc})
            log(f"{msg} | {time.time() - t0:.0f}s")
        if it == tc.max_iters:
            break

        x, y = get_batch(train_data, block, tc.batch_size, device)
        with ctx:
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            opt.step()

    if score_fn is None:
        log(f"done. best val loss {best_val:.3f}, saved to {tc.out_path}")
    else:
        log(f"done. best score {best_score:.3f} at iter {best_it} (val loss {best_val:.3f}), "
            f"saved to {tc.out_path}")
    return hist


def save_checkpoint(model: GPT, path: str, extra: dict | None = None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"config": asdict(model.cfg), "model": model.state_dict(), **(extra or {})}, path)


def load_checkpoint(path: str, device: str | None = None, **overrides) -> GPT:
    device = device or pick_device()
    ck = torch.load(path, map_location=device)
    cfg = GPTConfig(**{**ck["config"], **overrides})
    model = GPT(cfg)
    model.load_state_dict(ck["model"])
    return model.to(device)
