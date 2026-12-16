"""All architectures: dense control, ternary (A1), oscillatory SSM (A4),
temporal circulant conv (A7), multi-token-prediction (A10), hybrid conv+attn
(A16), ssm+attn chimera, kvfree attention (A30), halting FFN-recurrence (A6),
hash-routed expert FFNs (A8).

Contract: forward(ids [B,T]) -> dict(main_loss, aux_loss, nll_sum, n_tokens).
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
    hash32,
    hash_bucket,
    hash_iters,
    init_linear,
    is_common,
    rope,
)


def _ce(logits: torch.Tensor, targets: torch.Tensor):
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(),
        targets.reshape(-1),
        reduction="sum",
    )


class TernaryLinear(nn.Module):
    """A1: forward uses per-output-channel ternary weights (STE backward).

    After an export/reload round-trip the stored weight IS the reconstruction
    (codes x alpha, exactly what runner/main.cpp computes), so dequant_records
    flips `prequantized` and forward becomes a plain linear — otherwise the
    STE re-quantization would rescale everything by 1/alpha (~62x).
    """

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d_out, d_in))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.prequantized = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.prequantized:
            return F.linear(x, self.weight)
        w = self.weight
        alpha = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
        w_q = (w / alpha).round().clamp_(-1, 1)
        w_st = w + (w_q - w).detach()
        return F.linear(x, w_st)

    def ternary_weights(self):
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
    """Attention block; supports kvfree (A30) and halting (A6) variants."""

    def __init__(self, spec: Spec, idx: int = 0):
        super().__init__()
        d = spec.d
        self.idx = idx  # layer index (A37 layerroute hash bit)
        self.heads, self.kv, self.dh = spec.heads, spec.kv, spec.dh
        self.kvfree = spec.kvfree
        self.halting = spec.halting
        self.headroute = spec.headroute
        self.commonskip = spec.commonskip
        self.windowskip = spec.windowskip
        self.layerroute = spec.layerroute
        self.attroute = spec.attroute
        self.ln1 = LN(d)
        if spec.kvfree:
            self.q = _linear(d, d, spec.ternary)
        else:
            self.qkv = _linear(d, 3 * d, spec.ternary)
        self.attn_o = _linear(d, d, spec.ternary)
        self.ln2 = LN(d)
        self.ffn = SwiGLU(d, spec.ffn, spec.ternary)

    def attn(self, h, pos, tok_ids=None):
        B, T, d = h.shape
        H, dh = self.heads, self.dh
        x = self.ln1(h)
        if self.kvfree:
            q = self.q(x).view(B, T, H, dh).transpose(1, 2)
            k = x.view(B, T, H, dh).transpose(1, 2)
            v = k
        else:
            qkv = self.qkv(x).view(B, T, 3, H, dh)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
        q, k = rope(q, pos), rope(k, pos)
        if not self.kvfree and self.kv != H:
            k = k.repeat_interleave(H // self.kv, dim=1)
            v = v.repeat_interleave(H // self.kv, dim=1)
        wmask = None
        if self.windowskip and tok_ids is not None:
            # A27: a common byte may only see the last 64 positions
            common = is_common(tok_ids)  # [B, T_q]
            i = torch.arange(T, device=h.device)
            dist = i.view(T, 1) - i.view(1, T)  # i - j (>=0 under causality)
            far = common.view(B, 1, T, 1) & (dist.view(1, 1, T, T) >= 64)
            wmask = torch.zeros(B, 1, T, T, device=h.device)
            wmask.masked_fill_(far, float("-inf"))
        y = attention(q, k, v, wmask)  # [B, H, T, dh]
        if self.headroute and tok_ids is not None:
            # A21: only heads {2b, 2b+1} active for this token, b = hash bit
            b = (hash32(tok_ids) >> 16) & 1  # [B, T]
            hd = torch.arange(H, device=h.device) // 2  # [H]
            active = hd.view(1, 1, H) == b.unsqueeze(-1)  # [B,T,H]
            y = y * active.transpose(1, 2).unsqueeze(-1)   # [B,H,T,1]
        y = y.transpose(1, 2).reshape(B, T, d)
        if self.attroute and tok_ids is not None:
            # A54: skip attention for ~50% of (token, layer) pairs; the hash
            # mixes POSITION so no static fixed point can form (layerroute lesson)
            skip = ((hash32(tok_ids) ^ hash32(pos + 1)) >> self.idx) & 1
            h_new = h + self.attn_o(y)
            return torch.where(skip.bool().unsqueeze(-1), h, h_new)
        return h + self.attn_o(y)

    def ffn_once(self, h):
        return h + self.ffn(self.ln2(h))

    def forward(self, h, pos, tok_ids=None):
        if self.layerroute and tok_ids is not None:
            # A37: skip the whole layer for ~50% of tokens (bit l of id hash)
            skip = ((hash32(tok_ids) >> self.idx) & 1).bool().unsqueeze(-1)
            h_new = self._forward(h, pos, tok_ids)
            return torch.where(skip, h, h_new)
        return self._forward(h, pos, tok_ids)

    def _forward(self, h, pos, tok_ids=None):
        h = self.attn(h, pos, tok_ids)
        if self.halting and tok_ids is not None:
            h1 = self.ffn_once(h)
            h2 = self.ffn_once(h1)
            k = hash_iters(tok_ids).unsqueeze(-1)  # [B,T,1]
            h = torch.where(k == 2, h2, h1)
        elif self.commonskip and tok_ids is not None:
            out = self.ffn(self.ln2(h))
            keep = (~is_common(tok_ids)).unsqueeze(-1)  # [B,T,1]
            h = h + out * keep
        else:
            h = self.ffn_once(h)
        return h


class MoEBlock(nn.Module):
    """A8: shared attention + token-id-hash-routed expert FFNs."""

    def __init__(self, spec: Spec):
        super().__init__()
        d = spec.d
        self.heads, self.kv, self.dh = spec.heads, spec.kv, spec.dh
        self.E = spec.moe_e
        self.halting = spec.halting
        self.router = spec.router
        self.gatehalting = spec.gatehalting
        self.windowskip = spec.windowskip
        self.ln1 = LN(d)
        self.qkv = _linear(d, 3 * d, spec.ternary)
        self.attn_o = _linear(d, d, spec.ternary)
        self.ln2 = LN(d)
        if spec.router:
            self.gate = nn.Linear(d, spec.moe_e, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLU(d, spec.ffn, spec.ternary) for _ in range(self.E)]
        )

    def moe_ffn(self, h, tok_ids):
        xe = self.ln2(h)
        b = (hash32(tok_ids) >> 16) & (self.E - 1)  # [B,T] — power-of-2 E
        out = torch.zeros_like(xe)
        for e in range(self.E):
            m = b == e
            if bool(m.any()):
                out[m] = self.experts[e](xe[m])
        return h + out

    def forward(self, h, pos, tok_ids=None):
        B, T, d = h.shape
        H, dh = self.heads, self.dh
        x = self.ln1(h)
        qkv = self.qkv(x).view(B, T, 3, H, dh)
        q = rope(qkv[:, :, 0].transpose(1, 2), pos)
        k = rope(qkv[:, :, 1].transpose(1, 2), pos)
        v = qkv[:, :, 2].transpose(1, 2)
        wmask = None
        if self.windowskip and tok_ids is not None:
            # A27 (MoE variant): a common byte may only see the last 64
            # positions — same semantics as DenseBlock/runner attend_at j0.
            common = is_common(tok_ids)  # [B, T_q]
            i = torch.arange(T, device=h.device)
            dist = i.view(T, 1) - i.view(1, T)
            far = common.view(B, 1, T, 1) & (dist.view(1, 1, T, T) >= 64)
            wmask = torch.zeros(B, 1, T, T, device=h.device)
            wmask.masked_fill_(far, float("-inf"))
        y = attention(q, k, v, wmask).transpose(1, 2).reshape(B, T, d)
        h = h + self.attn_o(y)
        if tok_ids is None:
            raise ValueError("moe block requires token ids for routing")
        if self.router:
            # A8m: learned router — softmax weights, hard top-2 membership
            # (membership is straight-through; weights carry the router grad)
            if self.gatehalting:
                # A55: confidence-gated halting — top-1 router prob < 0.5 means
                # the router is unsure, so reapply the expert bank once. Confidence
                # is read from the PRE-loop ln2(h), mirroring runner/main.cpp.
                conf = self.gate(self.ln2(h)).softmax(-1).max(-1).values  # [B,T]
                h1 = self._router_ffn(h)
                h2 = self._router_ffn(h1)
                return torch.where((conf < 0.5).unsqueeze(-1), h2, h1)
            h1 = self._router_ffn(h)
            if self.halting:
                h2 = self._router_ffn(h1)
                k_ = hash_iters(tok_ids).unsqueeze(-1)  # [B,T,1]
                return torch.where(k_ == 2, h2, h1)
            return h1
        if self.halting:
            # A6xA8: expert bank re-applied for hash-selected tokens (cumulative)
            h1 = self.moe_ffn(h, tok_ids)
            h2 = self.moe_ffn(h1, tok_ids)
            k_ = hash_iters(tok_ids).unsqueeze(-1)  # [B,T,1]
            h = torch.where(k_ == 2, h2, h1)
            return h
        return self.moe_ffn(h, tok_ids)

    def _router_ffn(self, h):
        xe = self.ln2(h)
        p = self.gate(xe).softmax(-1)               # [B, T, E]
        w, idx2 = p.topk(2, dim=-1)                 # [B, T, 2]
        w = w / w.sum(-1, keepdim=True)
        out = torch.zeros_like(xe)
        for slot in range(2):
            e_idx = idx2[..., slot]                 # [B, T]
            wgt = w[..., slot].unsqueeze(-1)        # [B, T, 1]
            for e in range(self.E):
                m = e_idx == e
                if bool(m.any()):
                    out[m] = out[m] + wgt[m] * self.experts[e](xe[m])
        return h + out


@torch.jit.script
def _delta_scan(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                beta: torch.Tensor) -> torch.Tensor:
    """Scripted delta-rule recurrence. q,k,v,beta: [B,H,T,dh] -> y: [B,H,T,dh]."""
    B, H, T, dh = q.shape
    S = torch.zeros(B, H, dh, dh, dtype=q.dtype, device=q.device)
    out = torch.empty(T, B, H, dh, dtype=q.dtype, device=q.device)
    for t in range(T):
        kt = k[:, :, t]
        vt = v[:, :, t]
        qt = q[:, :, t]
        bt = beta[:, :, t]
        kn = (kt * kt).sum(-1, keepdim=True) + 1e-6          # [B,H,1]
        Sk = torch.matmul(S, kt.unsqueeze(-1)).squeeze(-1)   # [B,H,dh]
        delta = bt * (vt - Sk)                               # [B,H,dh]
        S = S + delta.unsqueeze(-1) * (kt / kn).unsqueeze(-2)
        out[t] = torch.matmul(S, qt.unsqueeze(-1)).squeeze(-1)
        # truncated BPTT: detach state every 8 steps — forward values are
        # bit-identical (parity-safe); only the gradient horizon is cut.
        if t % 8 == 7:
            S = S.detach()
    return out.permute(1, 2, 0, 3)


class DeltaBlock(nn.Module):
    """A22 delta-rule linear attention: S_t = S_{t-1} + β(v − S k)⊗(k/‖k‖²); y = S q.

    No softmax, no RoPE — position enters through the running state. Params:
    qkv + o_proj + elementwise beta vector (d) + shared FFN ≈ dense trunk.
    """

    def __init__(self, spec: Spec):
        super().__init__()
        d = spec.d
        self.heads, self.kv, self.dh = spec.heads, spec.kv, spec.dh
        self.ln1 = LN(d)
        self.qkv = _linear(d, 3 * d, spec.ternary)
        self.beta = nn.Parameter(torch.zeros(d))
        self.attn_o = _linear(d, d, spec.ternary)
        self.ln2 = LN(d)
        self.ffn = SwiGLU(d, spec.ffn, spec.ternary)

    def forward(self, h, pos, tok_ids=None):
        B, T, d = h.shape
        H, dh = self.heads, self.dh
        x = self.ln1(h)
        qkv = self.qkv(x).view(B, T, 3, H, dh)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, T, dh]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        beta = torch.sigmoid(x * self.beta).view(B, T, H, dh).transpose(1, 2)
        y = _delta_scan(q, k, v, beta)  # [B, H, T, dh]
        h = h + self.attn_o(y.transpose(1, 2).reshape(B, T, d))
        return h + self.ffn(self.ln2(h))


@torch.jit.script
def _osc_scan(delta: torch.Tensor, gain: torch.Tensor, u: torch.Tensor,
              omega: torch.Tensor, bd: torch.Tensor) -> torch.Tensor:
    """Scripted oscillatory recurrence. delta/gain/u: [B,T,d]; y: [B,T,d]."""
    B, T, d = delta.shape
    half = d // 2
    z_re = torch.zeros(B, half, dtype=delta.dtype, device=delta.device)
    z_im = torch.zeros(B, half, dtype=delta.dtype, device=delta.device)
    out = torch.empty(T, B, d, dtype=delta.dtype, device=delta.device)
    for t in range(T):
        dp = delta[:, t].view(B, half, 2).mean(dim=-1)
        th = dp * omega
        c = torch.cos(th)
        s = torch.sin(th)
        rn = c * z_re - s * z_im
        imn = s * z_re + c * z_im
        g = gain[:, t]
        ut = u[:, t]
        z_re = g[:, :half] * rn + bd[:half] * ut[:, :half]
        z_im = g[:, half:] * imn + bd[half:] * ut[:, half:]
        out[t] = torch.tanh(torch.cat([z_re, z_im], dim=-1))
    return out.transpose(0, 1)


class SSMBlock(nn.Module):
    """A4: input-modulated oscillatory rotation state-space block."""

    def __init__(self, spec: Spec):
        super().__init__()
        d, half = spec.d, spec.d // 2
        self.half = half
        self.ln1 = LN(d)
        self.w_u = nn.Linear(d, d, bias=False)
        self.w_o = nn.Linear(d, d, bias=False)
        self.a_d = nn.Parameter(torch.zeros(d))
        self.b_d = nn.Parameter(torch.zeros(d))
        self.a_g = nn.Parameter(torch.zeros(d))
        self.b_g = nn.Parameter(torch.zeros(d))
        self.bd = nn.Parameter(torch.zeros(d))
        omega = torch.exp(torch.linspace(math.log(0.01), math.log(0.9), half))
        self.register_buffer("omega0", omega, persistent=False)
        self.ln2 = LN(d)
        self.ffn = SwiGLU(d, spec.ffn, False)
        self.halting = spec.halting

    def forward(self, h, pos=None, tok_ids=None):
        x = self.ln1(h)
        u = self.w_u(x)
        delta = torch.sigmoid(self.a_d * x + self.b_d)
        gain = torch.sigmoid(self.a_g * x + self.b_g)
        y = _osc_scan(delta, gain, u, self.omega0, self.bd)
        h = h + self.w_o(y)
        if self.halting and tok_ids is not None:
            h1 = h + self.ffn(self.ln2(h))
            h2 = h1 + self.ffn(self.ln2(h1))
            k = hash_iters(tok_ids).unsqueeze(-1)  # [B,T,1]
            h = torch.where(k == 2, h2, h1)
            return h
        return h + self.ffn(self.ln2(h))


class ConvBlock(nn.Module):
    """A7: temporal circulant mixer — depthwise causal FIR with per-channel lags."""

    def __init__(self, spec: Spec):
        super().__init__()
        d, K = spec.d, spec.K
        self.K = K
        self.ln1 = LN(d)
        a = torch.zeros(K, d)
        a[0] = 1.0
        self.a = nn.Parameter(a)
        self.ln2 = LN(d)
        self.ffn = SwiGLU(d, spec.ffn, False)

    def forward(self, h, pos=None, tok_ids=None):
        x = self.ln1(h).transpose(1, 2)
        x = F.pad(x, (self.K - 1, 0))
        w = self.a.transpose(0, 1).reshape(self.a.shape[1], 1, self.K)
        y = F.conv1d(x, w, groups=x.shape[1]).transpose(1, 2)
        h = h + y
        h = h + self.ffn(self.ln2(h))
        return h


def param_count(spec: Spec) -> int:
    return sum(p.numel() for p in SLM(spec).parameters())


class SLM(nn.Module):
    def __init__(self, spec: Spec):
        super().__init__()
        self.spec = spec
        self.emb = nn.Embedding(spec.V, spec.d)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        blocks = []
        for i, kind in enumerate(spec.kinds):
            if kind == "attn":
                if spec.moe_e:
                    blocks.append(MoEBlock(spec))
                elif spec.deltaattn:
                    blocks.append(DeltaBlock(spec))
                else:
                    blocks.append(DenseBlock(spec, i))
            elif kind == "ssm":
                blocks.append(SSMBlock(spec))
            elif kind == "conv":
                blocks.append(ConvBlock(spec))
            else:
                raise ValueError(kind)
        self.blocks = nn.ModuleList(blocks)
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
        if torch.is_grad_enabled() and T >= 2048:
            # Long-seq training: recompute each block in backward so only ONE
            # block's activations (incl. its T x T attention matrix) live at a
            # time. Peak memory ~1 layer instead of L layers. Short sequences
            # (waves, parity, eval) keep the exact original path.
            from torch.utils.checkpoint import checkpoint
            for blk in self.blocks:
                h = checkpoint(blk, h, pos, ids, use_reentrant=False)
        else:
            for blk in self.blocks:
                h = blk(h, pos, ids)
        return self.ln_f(h)

    def forward(self, ids: torch.Tensor, targets: torch.Tensor):
        h = self.hidden(ids)
        logits = h @ self.emb.weight.t().float()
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
            "aux_loss": aux_sum / n,
            "nll_sum": nll,
            "n_tokens": n,
        }
