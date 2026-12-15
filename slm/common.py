"""Shared config, RoPE, data preparation, and model specifications.

Every architecture in this repo is defined against the same d/head/ffn budget
so parameter counts stay within +/-5% of the dense control (gate checked at
train time in slm.train).
"""
from __future__ import annotations

import math
import os
import urllib.request
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
TRAIN_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"
VALID_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"
TRAIN_BYTES = 90 * 1024 * 1024  # first 90 MB of the train split is plenty
VOCAB = 256  # byte-level tokenizer: id == byte value


def fetch_capped(url: str, path: str, max_bytes: int) -> int:
    """Download at most max_bytes from url into path. Returns bytes written."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return os.path.getsize(path)
    req = urllib.request.Request(url, headers={"User-Agent": "slm-research/1.0"})
    written = 0
    with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as f:
        while written < max_bytes:
            chunk = r.read(min(1 << 20, max_bytes - written))
            if not chunk:
                break
            f.write(chunk)
            written += len(chunk)
    return written


def prepare_data(data_dir: str, train_bytes: int = TRAIN_BYTES) -> dict:
    os.makedirs(data_dir, exist_ok=True)
    train_txt = os.path.join(data_dir, "train.txt")
    valid_txt = os.path.join(data_dir, "valid.txt")
    n_tr = fetch_capped(TRAIN_URL, train_txt, train_bytes)
    n_va = fetch_capped(VALID_URL, valid_txt, 16 * 1024 * 1024)
    if n_tr < 8 * 1024 * 1024:
        raise RuntimeError(f"train download too small: {n_tr} bytes")
    if n_va < 1024 * 1024:
        raise RuntimeError(f"valid download too small: {n_va} bytes")

    train_ids = np.memmap(train_txt, dtype=np.uint8, mode="r")
    valid_ids = np.memmap(valid_txt, dtype=np.uint8, mode="r")
    return {
        "train": train_ids,
        "valid": valid_ids,
        "train_bytes": int(n_tr),
        "valid_bytes": int(n_va),
    }


def sample_batch(data: np.ndarray, batch: int, seq: int, rng: np.random.Generator):
    """Random contiguous byte slices -> (x, y) uint8 tensors, y = x shifted by 1."""
    n = len(data)
    off = rng.integers(0, n - seq - 1, size=batch)
    idx = off[:, None] + np.arange(seq + 1)[None, :]
    buf = np.asarray(data[idx], dtype=np.int64)  # [B, seq+1]
    return torch.from_numpy(buf[:, :-1]), torch.from_numpy(buf[:, 1:])


# --------------------------------------------------------------------------
# Architectures
# --------------------------------------------------------------------------
@dataclass
class Spec:
    idea: str
    kind: str  # dense | ssm | conv
    L: int
    d: int
    ffn: int
    heads: int
    kv: int
    K: int = 0          # conv window (kind == conv)
    mtp_k: int = 0      # multi-token heads (idea == mtp)
    ternary: bool = False

    @property
    def dh(self) -> int:
        assert self.d % self.heads == 0
        return self.d // self.heads

    @property
    def V(self) -> int:
        return VOCAB


SPECS: dict[str, Spec] = {
    # dense control: L=6, d=256, m=3 -> ~5.18M params (incl. tied emb); full MHA (kv=heads)
    "dense": Spec("dense", "dense", L=6, d=256, ffn=768, heads=4, kv=4),
    # A1 ternary: same graph, weights fake-quantized to {+1,0,-1} in forward
    "ternary": Spec("ternary", "dense", L=6, d=256, ffn=768, heads=4, kv=4, ternary=True),
    # A4 oscillatory SSM: no attention, fp32 oscillator state, L=7
    "ssm": Spec("ssm", "ssm", L=7, d=256, ffn=768, heads=0, kv=0),
    # A7 temporal circulant (causal depthwise conv) mixer: L=9, K=16
    "conv": Spec("conv", "conv", L=9, d=256, ffn=768, heads=0, kv=0, K=16),
    # A10 multi-token-prediction: dense trunk + k=3 heads (+3.8% params)
    "mtp": Spec("mtp", "dense", L=6, d=256, ffn=768, heads=4, kv=4, mtp_k=3),
}


# --------------------------------------------------------------------------
# Building blocks (shared by torch models)
# --------------------------------------------------------------------------
def rope(x: torch.Tensor, pos: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Interleaved-pair RoPE. x: [B, H, T, dh]; pos: [T]. Matches runner/main.cpp."""
    B, H, T, dh = x.shape
    half = dh // 2
    inv = base ** (-2.0 * torch.arange(0, dh, 2, dtype=torch.float32, device=x.device) / dh)  # [half]
    ang = pos.to(torch.float32)[:, None] * inv[None, :]  # [T, half]
    c, s = torch.cos(ang), torch.sin(ang)
    x2 = x.reshape(B, H, T, half, 2)
    o0 = x2[..., 0] * c - x2[..., 1] * s
    o1 = x2[..., 0] * s + x2[..., 1] * c
    return torch.stack([o0, o1], dim=-1).reshape(B, H, T, dh)


class LN(nn.LayerNorm):
    pass


def init_linear(m: nn.Module):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


def attention(q, k, v, mask_causal: bool = True):
    """q,k,v: [B, H, T, dh] (k,v already GQA-expanded). Returns [B, H, T, dh]."""
    B, H, T, dh = q.shape
    att = (q @ k.transpose(-2, -1)) / math.sqrt(dh)  # [B,H,T,T]
    if mask_causal:
        m = torch.full((T, T), float("-inf"), device=q.device).triu(1)
        att = att + m
    att = att.softmax(dim=-1)
    return att @ v
