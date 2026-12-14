"""RecurBit-1: ternary diagonal-state recurrent LM for ARM CPU.

Parallel (chunkwise) forward for training; single-step recurrent forward for
inference with fixed-size state. Only NEON-friendly ops: matmul, cumsum,
elementwise, RMSNorm.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RecurBitConfig:
    vocab_size: int = 259  # 256 bytes + BOS/EOS/PAD
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    head_dim: int = 32  # n_heads * head_dim must == d_model
    state_size: int = 16  # S per head
    mlp_hidden: int = 512
    chunk_size: int = 32
    use_ternary: bool = True
    max_seq_len: int = 1024

    def __post_init__(self):
        assert self.n_heads * self.head_dim == self.d_model, (
            f"n_heads*head_dim ({self.n_heads}*{self.head_dim}) != d_model ({self.d_model})"
        )


CONFIGS = {
    "small": RecurBitConfig(d_model=128, n_layers=2, n_heads=4, head_dim=32,
                            state_size=16, mlp_hidden=256),
    "medium": RecurBitConfig(d_model=256, n_layers=4, n_heads=8, head_dim=32,
                             state_size=16, mlp_hidden=512),
    "large": RecurBitConfig(d_model=384, n_layers=6, n_heads=8, head_dim=48,
                            state_size=16, mlp_hidden=768),
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., dim)
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        x_norm = x * torch.rsqrt(var + self.eps)
        return (x_norm * self.weight).to(x.dtype)


class TernaryLinear(nn.Module):
    """Linear with ternary weights (-1/0/+1) via straight-through estimator.

    Forward: w_q = clamp(round(w/s), -1, 1) * s, s = mean(|w|) per output
    channel (detached). Backward: identity (STE). If use_ternary=False,
    behaves as a plain Linear (FP32 ablation).
    """

    def __init__(self, in_features: int, out_features: int,
                 bias: bool = False, use_ternary: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.use_ternary = use_ternary
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        if self.use_ternary:
            scale = w.abs().mean(dim=1, keepdim=True).detach().clamp(min=1e-5)
            w_tern = torch.clamp(torch.round(w / scale), -1.0, 1.0) * scale
            w_eff = w + (w_tern - w).detach()  # STE
        else:
            w_eff = w
        return F.linear(x, w_eff, self.bias)

    def ternary_values(self) -> torch.Tensor:
        """Return quantized ternary weights (detached) for packing/analysis."""
        w = self.weight.detach()
        scale = w.abs().mean(dim=1, keepdim=True).clamp(min=1e-5)
        return torch.clamp(torch.round(w / scale), -1.0, 1.0)


class DiagonalSSMMixer(nn.Module):
    """Diagonal SSM mixer with per-head scalar decay.

    State h: (B, H, Dh, S). Update h_t = decay*h_{t-1} + X_t (x) B_t.
    Output y_t[d] = sum_s h_t[d,s] * C_t[s], gated by SiLU(gate).
    """

    def __init__(self, cfg: RecurBitConfig):
        super().__init__()
        self.cfg = cfg
        self.H = cfg.n_heads
        self.Dh = cfg.head_dim
        self.S = cfg.state_size
        self.chunk_size = cfg.chunk_size
        d = cfg.d_model
        H, Dh, S = self.H, self.Dh, self.S
        use_t = cfg.use_ternary
        self.proj_x = TernaryLinear(d, H * Dh, bias=False, use_ternary=use_t)
        self.proj_b = TernaryLinear(d, H * S, bias=False, use_ternary=use_t)
        self.proj_c = TernaryLinear(d, H * S, bias=False, use_ternary=use_t)
        self.proj_gate = TernaryLinear(d, H * Dh, bias=False, use_ternary=use_t)
        self.out_proj = TernaryLinear(H * Dh, d, bias=False, use_ternary=use_t)
        # Skip connection scale per (head, dim), init to 1.
        self.Dskip = nn.Parameter(torch.ones(H, Dh))
        # Decay param: decay = 0.80 + 0.19*sigmoid(param) in [0.80, 0.99].
        # Init param=0 -> decay=0.895.
        self.decay_param = nn.Parameter(torch.zeros(H))

    def _decay(self) -> torch.Tensor:
        return 0.80 + 0.19 * torch.sigmoid(self.decay_param)  # (H,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Parallel chunkwise forward. x: (B, T, D) -> (B, T, D)."""
        Bsz, T, _ = x.shape
        H, Dh, S = self.H, self.Dh, self.S
        X = self.proj_x(x).view(Bsz, T, H, Dh)
        Bmat = self.proj_b(x).view(Bsz, T, H, S)
        Cmat = self.proj_c(x).view(Bsz, T, H, S)
        gate = self.proj_gate(x).view(Bsz, T, H, Dh)
        decay = self._decay().to(x.dtype)  # (H,)

        C = self.chunk_size
        state = torch.zeros(Bsz, H, Dh, S, device=x.device, dtype=x.dtype)
        ys = []
        for cs in range(0, T, C):
            ce = min(cs + C, T)
            Lc = ce - cs
            Xc = X[:, cs:ce]            # (B, Lc, H, Dh)
            Bc = Bmat[:, cs:ce]         # (B, Lc, H, S)
            Cc = Cmat[:, cs:ce]         # (B, Lc, H, S)
            outer = Xc.unsqueeze(-1) * Bc.unsqueeze(-2)  # (B, Lc, H, Dh, S)
            j = torch.arange(Lc, device=x.device, dtype=x.dtype)  # (Lc,)
            decay_pow = decay.unsqueeze(0) ** j.unsqueeze(1)      # (Lc, H)
            dp = decay_pow.view(1, Lc, H, 1, 1)
            outer_scaled = outer / dp.clamp(min=1e-6)
            local_cumsum = outer_scaled.cumsum(dim=1)             # (B, Lc, H, Dh, S)
            local_sum = local_cumsum * dp
            # Incoming state is decayed once on the first token in the chunk:
            # h_t = decay^(t+1) h_in + sum_j decay^(t-j) outer_j.
            state_t = local_sum + state.unsqueeze(1) * (dp * decay.view(1, 1, H, 1, 1))  # (B, Lc, H, Dh, S)
            y_c = (state_t * Cc.unsqueeze(-2)).sum(dim=-1)        # (B, Lc, H, Dh)
            y_c = y_c + Xc * self.Dskip
            y_c = y_c * F.silu(gate[:, cs:ce])
            ys.append(y_c)
            state = state_t[:, -1]  # (B, H, Dh, S)
        y = torch.cat(ys, dim=1).view(Bsz, T, H * Dh)
        return self.out_proj(y)

    def init_state(self, batch_size: int, device=None, dtype=None):
        return torch.zeros(batch_size, self.H, self.Dh, self.S,
                           device=device, dtype=dtype or torch.float32)

    def step(self, x_t: torch.Tensor, state: torch.Tensor):
        """Recurrent single-token step. x_t: (B, D), state: (B,H,Dh,S).

        Returns (out (B,D), new_state (B,H,Dh,S)).
        """
        Bsz = x_t.shape[0]
        H, Dh, S = self.H, self.Dh, self.S
        X = self.proj_x(x_t).view(Bsz, H, Dh)
        Bmat = self.proj_b(x_t).view(Bsz, H, S)
        Cmat = self.proj_c(x_t).view(Bsz, H, S)
        gate = self.proj_gate(x_t).view(Bsz, H, Dh)
        decay = self._decay().to(x_t.dtype).view(1, H, 1, 1)
        outer = X.unsqueeze(-1) * Bmat.unsqueeze(-2)  # (B,H,Dh,S)
        state = state * decay + outer
        y = (state * Cmat.unsqueeze(-2)).sum(dim=-1)  # (B,H,Dh)
        y = y + X * self.Dskip
        y = y * F.silu(gate)
        out = self.out_proj(y.view(Bsz, H * Dh))
        return out, state


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: RecurBitConfig):
        super().__init__()
        d, h = cfg.d_model, cfg.mlp_hidden
        use_t = cfg.use_ternary
        self.proj_gate = TernaryLinear(d, h, bias=False, use_ternary=use_t)
        self.proj_up = TernaryLinear(d, h, bias=False, use_ternary=use_t)
        self.proj_down = TernaryLinear(h, d, bias=False, use_ternary=use_t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_down(F.silu(self.proj_gate(x)) * self.proj_up(x))


class RecurBitBlock(nn.Module):
    def __init__(self, cfg: RecurBitConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.mixer = DiagonalSSMMixer(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLUMLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class RecurBitLM(nn.Module):
    def __init__(self, cfg: RecurBitConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([RecurBitBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, T) long -> logits (B, T, V)."""
        x = self.embed(tokens)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        # Tied head: logits = x @ embed.T
        return F.linear(x, self.embed.weight)

    def init_states(self, batch_size: int, device=None, dtype=None):
        return [blk.mixer.init_state(batch_size, device=device, dtype=dtype)
                for blk in self.blocks]

    def step(self, token: torch.Tensor, states):
        """Single-token recurrent step. token: (B,) long.

        Returns (logits (B,V), new_states list).
        """
        x = self.embed(token)  # (B, D)
        new_states = []
        for blk, st in zip(self.blocks, states):
            h = blk.norm1(x)
            h, st_new = blk.mixer.step(h, st)
            x = x + h
            h2 = blk.mlp(blk.norm2(x))
            x = x + h2
            new_states.append(st_new)
        x = self.final_norm(x)
        logits = F.linear(x, self.embed.weight)
        return logits, new_states

    @torch.no_grad()
    def generate(self, prompt_tokens, max_new: int = 200, temperature: float = 0.8,
                 top_k: int = 40, device=None):
        """Autoregressive generation via recurrent steps. Returns list of ints."""
        device = device or next(self.parameters()).device
        self.eval()
        tokens = list(prompt_tokens)
        # Prime states with prompt (parallel prefill via steps for simplicity;
        # prompt is short so step-by-step is fine and matches inference path).
        states = self.init_states(1, device=device)
        last_logits = None
        for tok in tokens:
            t = torch.tensor([tok], dtype=torch.long, device=device)
            last_logits, states = self.step(t, states)
        out = list(tokens)
        for _ in range(max_new):
            logits = last_logits[0].float() / max(temperature, 1e-6)
            if top_k and top_k < logits.numel():
                vals, idx = torch.topk(logits, top_k)
                probs = torch.softmax(vals, dim=-1)
                pick = torch.multinomial(probs, 1).item()
                nxt = int(idx[pick].item())
            else:
                probs = torch.softmax(logits, dim=-1)
                nxt = int(torch.multinomial(probs, 1).item())
            out.append(nxt)
            t = torch.tensor([nxt], dtype=torch.long, device=device)
            last_logits, states = self.step(t, states)
        return out

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def state_bytes(self) -> int:
        """Total recurrent state size in bytes (fp32)."""
        n = self.cfg.n_layers * self.cfg.n_heads * self.cfg.head_dim * self.cfg.state_size
        return n * 4


def bytes_to_tokens(data: bytes) -> list[int]:
    """Byte-level tokenization: byte value + 3 (0,1,2 reserved for PAD/BOS/EOS)."""
    return [b + 3 for b in data]


def tokens_to_bytes(tokens) -> bytes:
    return bytes(max(0, min(255, t - 3)) for t in tokens if t >= 3)


def pack_ternary(model: RecurBitLM) -> dict:
    """Pack ternary weights to 2 bits each (4 per byte). Returns dict of arrays."""
    import numpy as np
    packed = {}
    total_weights = 0
    total_bytes = 0
    for name, mod in model.named_modules():
        if isinstance(mod, TernaryLinear) and mod.use_ternary:
            vals = mod.ternary_values().cpu().numpy().astype(np.int8)  # -1/0/1
            # Map: -1->2 (10), 0->0 (00), 1->1 (01)
            codes = np.where(vals == -1, 2, np.where(vals == 1, 1, 0)).astype(np.uint8)
            flat = codes.ravel()
            # Pad to multiple of 4
            pad = (4 - flat.size % 4) % 4
            if pad:
                flat = np.concatenate([flat, np.zeros(pad, dtype=np.uint8)])
            b = (flat[0::4] | (flat[1::4] << 2) | (flat[2::4] << 4) | (flat[3::4] << 6)).astype(np.uint8)
            packed[name + ".packed"] = b
            packed[name + ".shape"] = np.array(vals.shape, dtype=np.int64)
            total_weights += vals.size
            total_bytes += b.nbytes
    packed["_total_weights"] = np.array([total_weights], dtype=np.int64)
    packed["_total_bytes"] = np.array([total_bytes], dtype=np.int64)
    return packed
