"""All wave-1 architectures: dense control, ternary (A1), oscillatory SSM (A4),
temporal circulant conv (A7), multi-token-prediction (A10).

Contract for every model:
    forward(ids [B,T]) -> dict(
        main_loss: scalar CE (next-token, tied head),
        aux_loss:  scalar (0 for most ideas),
        nll_sum:   scalar sum of token NLLs (for ppl),
        n_tokens:  int,
    )
Training minimizes main_loss + aux_loss. Eval ppl uses main_loss only.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import (
    LN,
    Spec,
    attention,
    init_linear,
    rope,
)


def _ce(logits: torch.Tensor, targets: torch.Tensor):
    """logits [B,T,V], targets [B,T] -> (nll_sum, n_tokens)."""
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(),
        targets.reshape(-1),
        reduction="sum",
    )


class TernaryLinear(nn.Module):
    """A1: forward uses per-output-channel ternary weights (STE backward)."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d_out, d_in))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        alpha = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
        w_q = (w / alpha).round().clamp_(-1, 1)
        w_st = w + (w_q - w).detach()  # forward = ternary, backward = identity
        return F.linear(x, w_st)

    def ternary_weights(self):
        """Export path: returns (alpha [out], codes [out,in] in {0,1,2})."""
        w = self.weight.detach()
        alpha = w.abs().mean(dim=1).clamp_min(1e-8)
        q = (w / alpha[:, None]).round().clamp_(-1, 1)
        codes = torch.where(q > 0, 1, torch.where(q < 0, 2, 0)).to(torch.uint8)
        return alpha.float(), codes


def _linear(d_in: int, d_out: int, ternary: bool) -> nn.Module:
    if ternary:
        return TernaryLinear(d_in, d_out)
    return nn.Linear(d_in, d_out, bias=False)


class SwiGLU(nn.Module):
    def __init__(self, d: int, f: int, ternary: bool = False):
        super().__init__()
        self.gate = _linear(d, f, ternary)
        self.up = _linear(d, f, ternary)
        self.down = _linear(f, d, ternary)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class DenseBlock(nn.Module):
    def __init__(self, spec: Spec):
        super().__init__()
        d = spec.d
        self.ln1 = LN(d)
        self.qkv = _linear(d, 3 * d, spec.ternary)
        self.attn_o = _linear(d, d, spec.ternary)
        self.ln2 = LN(d)
        self.ffn = SwiGLU(spec.d, spec.ffn, spec.ternary)

    def forward(self, h, pos):
        B, T, d = h.shape
        x = self.ln1(h)
        qkv = self.qkv(x).view(B, T, 3, self.heads, self.dh)
        q = qkv[:, :, 0].transpose(1, 2)  # [B,H,T,dh]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q, k = rope(q, pos), rope(k, pos)
        k = k.repeat_interleave(self.heads // self.kv, dim=1)
        v = v.repeat_interleave(self.heads // self.kv, dim=1)
        y = attention(q, k, v).transpose(1, 2).reshape(B, T, d)
        h = h + self.attn_o(y)
        h = h + self.ffn(self.ln2(h))
        return h


class SSMBlock(nn.Module):
    """A4: input-modulated oscillatory rotation state-space block (no attention)."""

    def __init__(self, spec: Spec):
        super().__init__()
        d, half = spec.d, spec.d // 2
        self.half = half
        self.ln1 = LN(d)
        self.w_u = _linear(d, d, False)
        self.w_o = _linear(d, d, False)
        self.a_d = nn.Parameter(torch.zeros(d))
        self.b_d = nn.Parameter(torch.zeros(d))
        self.a_g = nn.Parameter(torch.zeros(d))
        self.b_g = nn.Parameter(torch.zeros(d))
        self.bd = nn.Parameter(torch.zeros(d))
        omega = torch.exp(torch.linspace(math.log(0.01), math.log(0.9), half))
        self.register_buffer("omega0", omega, persistent=False)
        self.ln2 = LN(d)
        self.ffn = SwiGLU(spec.d, spec.ffn, spec.ternary)

    def forward(self, h):
        B, T, d = h.shape
        half = self.half
        x = self.ln1(h)
        u = self.w_u(x)
        delta = torch.sigmoid(self.a_d * x + self.b_d)
        gain = torch.sigmoid(self.a_g * x + self.b_g)
        theta = self._theta(delta)  # [B,T,half]
        z_re = h.new_zeros(B, half)
        z_im = h.new_zeros(B, half)
        ys = []
        for t in range(T):
            c = torch.cos(theta[:, t])
            s = torch.sin(theta[:, t])
            re_n = c * z_re - s * z_im
            im_n = s * z_re + c * z_im
            g = gain[:, t]
            ut = u[:, t]
            z_re = g[:, :half] * re_n + self.bd[:half] * ut[:, :half]
            z_im = g[:, half:] * im_n + self.bd[half:] * ut[:, half:]
            ys.append(torch.tanh(torch.cat([z_re, z_im], dim=-1)))
        r = torch.stack(ys, dim=1)  # [B,T,d]
        h = h + self.w_o(r)
        h = h + self.ffn(self.ln2(h))
        return h

    def _theta(self, delta):
        B, T, d = delta.shape
        half = self.half
        dp = delta.view(B, T, half, 2).mean(-1)  # pair-mean modulation
        return dp * self.omega0  # broadcasting [B,T,half] * [half]


class ConvBlock(nn.Module):
    """A7: temporal circulant mixer — depthwise causal FIR with per-channel lags."""

    def __init__(self, spec: Spec):
        super().__init__()
        d, K = spec.d, spec.K
        self.K = K
        self.ln1 = LN(d)
        a = torch.zeros(K, d)
        a[0] = 1.0
        self.a = nn.Parameter(a)  # lag 0 = identity at init
        self.ln2 = LN(d)
        self.ffn = SwiGLU(spec.d, spec.ffn, spec.ternary)

    def forward(self, h, pos=None):
        x = self.ln1(h).transpose(1, 2)  # [B,d,T]
        x = F.pad(x, (self.K - 1, 0))  # causal left pad
        w = self.a.transpose(0, 1).reshape(self.a.shape[1], 1, self.K)  # [d,1,K]
        y = F.conv1d(x, w, groups=x.shape[1]).transpose(1, 2)  # [B,T,d]
        h = h + y
        h = h + self.ffn(self.ln2(h))
        return h


class SLMMeta(type):
    """Counts parameters of the dense control for the +/-5% gate."""


def dense_param_count(spec: Spec) -> int:
    """Analytic count of the dense control (no allocation of the full model)."""
    d, f, V = spec.d, spec.ffn, spec.V
    per_layer = 4 * d + 4 * d * d + 3 * d * f  # ln1+ln2, qkv+o, swiglu ffn
    total = V * d + spec.L * per_layer + 2 * d  # emb (tied) + layers + ln_f
    return total


class SLM(nn.Module):
    def __init__(self, spec: Spec):
        super().__init__()
        self.spec = spec
        self.emb = nn.Embedding(spec.V, spec.d)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        if spec.kind == "dense":
            self.blocks = nn.ModuleList([DenseBlock(spec) for _ in range(spec.L)])
            for b in self.blocks:
                b.heads, b.kv, b.dh = spec.heads, spec.kv, spec.dh
        elif spec.kind == "ssm":
            self.blocks = nn.ModuleList([SSMBlock(spec) for _ in range(spec.L)])
        elif spec.kind == "conv":
            self.blocks = nn.ModuleList([ConvBlock(spec) for _ in range(spec.L)])
        else:
            raise ValueError(spec.kind)
        self.ln_f = LN(spec.d)
        if spec.mtp_k:
            h2 = spec.d // 2
            self.heads_mtp = nn.ModuleList(
                [nn.Sequential(nn.Linear(spec.d, h2), nn.GELU(), nn.Linear(h2, spec.V))
                 for _ in range(spec.mtp_k)]
            )
        self.apply(init_linear)

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device)
        h = self.emb(ids)
        for blk in self.blocks:
            if isinstance(blk, SSMBlock):
                h = blk(h)
            else:
                h = blk(h, pos)
        return self.ln_f(h)

    def forward(self, ids: torch.Tensor, targets: torch.Tensor):
        h = self.hidden(ids)
        logits = h @ self.emb.weight.t().float()  # tied head
        n = targets.numel()
        nll = _ce(logits, targets)
        aux_sum = logits.new_zeros(())
        if self.spec.mtp_k:
            T = ids.shape[1]
            for j in range(1, self.spec.mtp_k + 1):
                lj = self.heads_mtp[j - 1](h[:, : T - j])
                aux_sum = aux_sum + _ce(lj, targets[:, j:]) * 0.2
        return {
            "main_loss": nll / n,
            "aux_loss": aux_sum / n,  # per-token scale, same units as main
            "nll_sum": nll,
            "n_tokens": n,
        }
