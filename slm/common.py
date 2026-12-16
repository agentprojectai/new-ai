"""Shared config, RoPE, data preparation, and model specifications.

Every architecture is defined against the same budget so parameter counts stay
within +/-5% of the dense control (gate checked at train time in slm.train).
"""
from __future__ import annotations

import math
import os
import urllib.request
from dataclasses import dataclass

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
# Deterministic token-id hashing (must match runner/main.cpp exactly)
# --------------------------------------------------------------------------
def hash32(tok: torch.Tensor) -> torch.Tensor:
    """uint32 multiply-hash of token ids, mirroring C++ (id * 2654435761u)."""
    return ((tok.to(torch.int64) * 2654435761) & 0xFFFFFFFF)


def hash_bucket(tok: torch.Tensor) -> torch.Tensor:
    """Expert/route bucket in 0..3 (moe2)."""
    return ((hash32(tok) >> 16) & 3).long()


def hash_iters(tok: torch.Tensor) -> torch.Tensor:
    """Halting iteration count in {1,2}."""
    return 1 + ((hash32(tok) >> 16) & 1)


# --------------------------------------------------------------------------
# Architectures
# --------------------------------------------------------------------------
@dataclass
class Spec:
    idea: str
    kinds: tuple          # per-layer: "attn" | "ssm" | "conv"
    d: int
    ffn: int
    heads: int
    kv: int
    K: int = 0            # conv window (kind == "conv")
    mtp_k: int = 0        # multi-token heads (idea == "mtp")
    ternary: bool = False
    kvfree: bool = False  # A30: attention with projection-free K/V (= ln1(x))
    moe_e: int = 0        # A8: >0 -> hash-routed expert FFNs (shared attention)
    halting: bool = False # A6: FFN re-applied 1-2x per token by id hash
    headroute: bool = False  # A21: 2-of-4 attn heads active per token by id hash
    deltaattn: bool = False  # A22: delta-rule linear-attention state (no softmax/rope)
    commonskip: bool = False  # A9: skip FFN for high-frequency bytes
    router: bool = False     # A8m: learned top-2 softmax router over experts (vs id hash)
    windowskip: bool = False  # A27: frequent bytes attend only the last 64 positions
    layerroute: bool = False  # A37: per token per layer skip when (hash32(tok)>>l)&1
    attroute: bool = False   # A54: skip ATTENTION (keep FFN) when pos-mixed hash bit set
    gatehalting: bool = False  # A55: iters from ROUTER CONFIDENCE (top-1 p<0.5) not hash

    @property
    def L(self) -> int:
        return len(self.kinds)

    @property
    def dh(self) -> int:
        assert self.d % self.heads == 0
        return self.d // self.heads

    @property
    def V(self) -> int:
        return VOCAB


SPECS: dict[str, Spec] = {
    # control: L=6, d=256, ffn=768 -> 5,184,000 params (incl. tied emb); full MHA
    "dense": Spec("dense", ("attn",) * 6, d=256, ffn=768, heads=4, kv=4),
    # A1 ternary: same graph, all linears fake-quantized to {+1,0,-1}
    "ternary": Spec("ternary", ("attn",) * 6, d=256, ffn=768, heads=4, kv=4, ternary=True),
    # A4 oscillatory SSM (wave-2: scripted scan)
    "ssm": Spec("ssm", ("ssm",) * 7, d=256, ffn=768, heads=0, kv=0),
    # A7 temporal circulant mixer
    "conv": Spec("conv", ("conv",) * 9, d=256, ffn=768, heads=0, kv=0, K=16),
    # A10 multi-token-prediction: dense trunk + k=3 heads (+3.8% params)
    "mtp": Spec("mtp", ("attn",) * 6, d=256, ffn=768, heads=4, kv=4, mtp_k=3),
    # A16 hybrid: 4 conv + 2 attention layers, ffn=992 -> exactly 5,184,000
    "hybrid": Spec("hybrid", ("conv",) * 4 + ("attn",) * 2, d=256, ffn=992, heads=4, kv=4, K=16),
    # chimera: 5 oscillatory-SSM + 2 attention layers -> 5,390,592 (+4.0%)
    "hybsm": Spec("hybsm", ("ssm",) * 5 + ("attn",) * 2, d=256, ffn=768, heads=4, kv=4),
    # A30 kvfree: projection-free K/V attention, L=7 -> 5,119,488 (-1.3%)
    "kvfree": Spec("kvfree", ("attn",) * 7, d=256, ffn=768, heads=4, kv=4, kvfree=True),
    # A6 halting: 3 unique attn blocks, ffn=1880, per-token 1-2x FFN recurrence
    "halting": Spec("halting", ("attn",) * 3, d=256, ffn=1880, heads=4, kv=4, halting=True),
    # A8 moe2: 2 attn layers + 4 hash-routed ffn experts each -> 5,308,928 (+2.4%)
    "moe2": Spec("moe2", ("attn",) * 2, d=256, ffn=768, heads=4, kv=4, moe_e=4),
    # wave 3 -------------------------------------------------------------
    # A6xA8 moe-halt: champion + hash-gated tied-ffn reapplication (dynamic depth)
    "moe-halt": Spec("moe-halt", ("attn",) * 2, d=256, ffn=768, heads=4, kv=4,
                     moe_e=4, halting=True),
    # A21 headroute: same tensors as dense; per token only heads {2b,2b+1} active
    "headroute": Spec("headroute", ("attn",) * 6, d=256, ffn=768, heads=4, kv=4,
                      headroute=True),
    # A22 deltaattn: L=2 delta-rule blocks, ffn=2976 -> 5,184,192 (param-matched).
    # L=2 keeps the sequential scan affordable: ~2x dense step time, not 4x.
    "deltaattn": Spec("deltaattn", ("attn",) * 2, d=256, ffn=2976, heads=4, kv=4,
                      deltaattn=True),
    # A9 commonskip: dense trunk, FFN skipped for the 10 most frequent bytes
    "commonskip": Spec("commonskip", ("attn",) * 6, d=256, ffn=768, heads=4, kv=4,
                       commonskip=True),
    # wave 4 -------------------------------------------------------------
    # A8m routelearn: learned router (Linear(d->4) softmax, top-2 weighted)
    # replaces the fixed id hash; L=2 -> same cheap-step flywheel as moe2
    "routelearn": Spec("routelearn", ("attn",) * 2, d=256, ffn=768, heads=4, kv=4,
                       moe_e=4, router=True),
    # A4xA8 ssmmoe: 1 oscillatory-SSM block + 1 hash-routed MoE-attn block;
    # ffn=1240 lifts the 2-layer param count into the ±5% gate (1.0091)
    "ssmmoe": Spec("ssmmoe", ("ssm", "attn"), d=256, ffn=1240, heads=4, kv=4,
                   moe_e=4),
    # A27 windowskip: dense trunk; common bytes attend only last 64 positions
    "windowskip": Spec("windowskip", ("attn",) * 6, d=256, ffn=768, heads=4, kv=4,
                       windowskip=True),
    # A37 layerroute: dense trunk; per token per layer 50% skip by id hash
    "layerroute": Spec("layerroute", ("attn",) * 6, d=256, ffn=768, heads=4, kv=4,
                       layerroute=True),
    # wave 5 -------------------------------------------------------------
    # route-halt: learned router x hash-gated expert reapplication (fusion)
    "route-halt": Spec("route-halt", ("attn",) * 2, d=256, ffn=768, heads=4, kv=4,
                       moe_e=4, router=True, halting=True),
    # A55 routegate (wild): routelearn x confidence-gated halting — the learned
    # router decides where compute matters (skip only low-confidence tokens)
    "routegate": Spec("routegate", ("attn",) * 2, d=256, ffn=768, heads=4, kv=4,
                      moe_e=4, router=True, gatehalting=True),
    # haltwin: moe-halt x windowskip — span-capped attention over halting MoE
    "haltwin": Spec("haltwin", ("attn",) * 2, d=256, ffn=768, heads=4, kv=4,
                    moe_e=4, halting=True, windowskip=True),
    # ssmroute: ssmmoe x learned router (chimera + learned routing)
    "ssmroute": Spec("ssmroute", ("ssm", "attn"), d=256, ffn=1240, heads=4, kv=4,
                     moe_e=4, router=True),
    # ssmhalt: ssmmoe x halting — hash-gated ffn reapplication on both blocks
    "ssmhalt": Spec("ssmhalt", ("ssm", "attn"), d=256, ffn=1240, heads=4, kv=4,
                    moe_e=4, halting=True),
    # A54 attroute: dense trunk; attention skipped per token/layer with a
    # POSITION-MIXED hash (breaks the layerroute static-attractor failure mode)
    "attroute": Spec("attroute", ("attn",) * 6, d=256, ffn=768, heads=4, kv=4,
                     attroute=True),
    # moe8: champion mutation — 8 narrower experts (ffn=374 -> 1.0008 params)
    "moe8": Spec("moe8", ("attn",) * 2, d=256, ffn=374, heads=4, kv=4,
                 moe_e=8, halting=True),
    # ---- agentic track (MiniCPM5-2B comparison) ------------------------
    # agent: dense L=8, d=384, ffn=1152, MHA 6/6 (r=1) -> 15,446,784 params
    # (~16 MB int8; vs MiniCPM5-2B 2.52B / ~1.4 GB int4 — 90x smaller).
    # Sized for BFCL single-turn: schema mapping needs capacity + long
    # context (trained at seq 4096 bytes; kv=heads because the GQA path
    # (kv != heads) was never exercised on either side of the stack).
    "agent": Spec("agent", ("attn",) * 8, d=384, ffn=1152, heads=6, kv=6),
}

# A9: bytes whose FFN is skipped under commonskip. FIXED constant — must be
# identical in runner/main.cpp (integer-exact gate, no float-threshold flips).
# space e a i o t n s h r — ~65% of English byte traffic.
COMMON_BYTES = frozenset({32, 97, 101, 105, 111, 116, 110, 115, 104, 114})
_COMMON_LUT = torch.zeros(256, dtype=torch.bool)
_COMMON_LUT[sorted(COMMON_BYTES)] = True


def is_common(tok: torch.Tensor) -> torch.Tensor:
    """[B,T] bool — True where the byte is in COMMON_BYTES."""
    return _COMMON_LUT[tok]


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
def rope(x: torch.Tensor, pos: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Interleaved-pair RoPE. x: [B, H, T, dh]; pos: [T]. Matches runner/main.cpp."""
    B, H, T, dh = x.shape
    half = dh // 2
    inv = base ** (-2.0 * torch.arange(0, dh, 2, dtype=torch.float32, device=x.device) / dh)
    ang = pos.to(torch.float32)[:, None] * inv[None, :]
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


def attention(q, k, v, mask=None):
    """q,k,v: [B, H, T, dh]. Causal softmax attention.

    mask: optional additive [B, 1, T, T] (0 or -inf) applied before softmax —
    used by windowskip to cap the attention span of frequent bytes.

    Long sequences (T >= 2048, no custom mask) route through fused CPU SDPA:
    it does not materialize the T x T matrix (peak RSS stays ~0.6 GB at
    T=4096 vs OOM with the explicit matrix) and differs from the manual
    path by <= 1e-6 — the accepted act-drift class. T < 2048 keeps the
    exact legacy path so wave parity stays bit-identical.
    """
    B, H, T, dh = q.shape
    if T >= 2048 and mask is None:
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True)
    att = (q @ k.transpose(-2, -1)) / math.sqrt(dh)
    m = torch.full((T, T), float("-inf"), device=q.device).triu(1)
    att = att + m
    if mask is not None:
        att = att + mask
    return att.softmax(dim=-1) @ v
