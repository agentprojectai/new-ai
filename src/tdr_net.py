"""
TDR-Net: Ternary Diagonal Recurrence Network
A byte-level language model co-designed for smartphone CPU inference.

Key ideas:
- Byte-level (vocab=256), no tokenizer.
- Diagonal linear recurrence (MinGRU-style) for O(1)-per-token constant-memory generation.
- Ternary {-1,0,+1} weights with STE for multiply-light inference.
- Depthwise causal conv for local byte n-gram mixing.

This file is the reference PyTorch implementation used for training and export.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TDRConfig:
    vocab_size: int = 256
    d_model: int = 256
    n_layers: int = 6
    d_ffn: int = 512
    conv_kernel: int = 4
    dropout: float = 0.0
    tie_embeddings: bool = True

    def __post_init__(self):
        if self.d_ffn is None:
            self.d_ffn = self.d_model * 2

    @property
    def n_params_estimate(self) -> int:
        # rough estimate
        emb = self.vocab_size * self.d_model
        per_block = (
            self.d_model  # norm1
            + self.d_model * self.conv_kernel  # dwconv
            + 3 * self.d_model * self.d_model  # wz, wv, wo
            + self.d_model  # norm2
            + 3 * self.d_model * self.d_ffn  # ffn w1,w2,w3
        )
        head = 0 if self.tie_embeddings else self.vocab_size * self.d_model
        final_norm = self.d_model
        return emb + self.n_layers * per_block + head + final_norm


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    return (x.float() * rms).type_as(x) * weight


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.weight, self.eps)


def ternary_quantize(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    BitNet b1.58-style ternary quantization with per-output-channel absmean scale.
    Returns (quantized_weight_scaled, scale) where the effective weight is
    scale * round(clamp(weight/scale, -1, 1)) in {-scale, 0, +scale}.
    STE: gradient flows through the latent weight.
    """
    # weight: (out, in)
    scale = weight.abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
    w_scaled = weight / scale
    w_q = torch.round(torch.clamp(w_scaled, -1.0, 1.0))
    # Straight-through estimator on the scaled ternary weight
    w_q_scaled = weight + (w_q * scale - weight).detach()
    return w_q_scaled, scale.detach()


class TernaryLinear(nn.Module):
    """Linear layer with ternary-quantized weights (STE training). No bias."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self._init_weight()

    def _init_weight(self):
        # Small init scaled for ternary training
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q_scaled, _ = ternary_quantize(self.weight)
        return F.linear(x, w_q_scaled)

    def quantized_weight(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return integer ternary weight {-1,0,1} and per-channel scale for export."""
        scale = self.weight.abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
        w_q = torch.round(torch.clamp(self.weight / scale, -1.0, 1.0)).to(torch.int8)
        return w_q, scale


class TernarySwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ffn: int):
        super().__init__()
        self.w_gate = TernaryLinear(d_model, d_ffn)
        self.w_up = TernaryLinear(d_model, d_ffn)
        self.w_down = TernaryLinear(d_ffn, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class DepthwiseCausalConv1d(nn.Module):
    """Depthwise causal conv for local mixing. Very cheap on CPU/NEON."""

    def __init__(self, d_model: int, kernel_size: int = 4):
        super().__init__()
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.empty(d_model, 1, kernel_size))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        b, t, d = x.shape
        x_c = x.transpose(1, 2)  # (B, D, T)
        # causal pad on the left
        x_c = F.pad(x_c, (self.kernel_size - 1, 0))
        y = F.conv1d(x_c, self.weight, groups=d)
        return y.transpose(1, 2)  # (B, T, D)

    def forward_step(self, x_t: torch.Tensor, conv_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Single-token step.
        x_t: (B, D)
        conv_state: (B, D, K-1) previous inputs
        returns: (B, D), new_conv_state
        """
        b, d = x_t.shape
        k = self.kernel_size
        # build window: [state, x_t]
        x_c = torch.cat([conv_state, x_t.unsqueeze(-1)], dim=-1)  # (B, D, K)
        # depthwise conv: sum over kernel
        w = self.weight.squeeze(1)  # (D, K)
        y = (x_c * w.unsqueeze(0)).sum(dim=-1)  # (B, D)
        new_state = x_c[:, :, 1:]  # drop oldest
        return y, new_state


def diagonal_recurrence(
    g: torch.Tensor, v: torch.Tensor, state: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    MinGRU-style diagonal recurrence.
    g: (B, T, D) gate in (0,1)  -- acts as "write" strength
    v: (B, T, D) value
    state: (B, D) previous state
    Returns:
        out: (B, T, D) states for each timestep
        last_state: (B, D)
    Recurrence: s_t = (1 - g_t) * s_{t-1} + g_t * v_t
    """
    b, t, d = g.shape
    if state is None:
        s = torch.zeros(b, d, device=g.device, dtype=g.dtype)
    else:
        s = state

    outs = []
    # Simple sequential scan. T is small (<=256) so this is fine on CPU.
    # Keep vectorized over B,D.
    one_minus_g = 1.0 - g
    for i in range(t):
        s = one_minus_g[:, i] * s + g[:, i] * v[:, i]
        outs.append(s)
    out = torch.stack(outs, dim=1)  # (B, T, D)
    return out, s


class TDRBlock(nn.Module):
    def __init__(self, cfg: TDRConfig):
        super().__init__()
        d = cfg.d_model
        self.norm1 = RMSNorm(d)
        self.dwconv = DepthwiseCausalConv1d(d, cfg.conv_kernel)
        self.w_gate = TernaryLinear(d, d)
        self.w_value = TernaryLinear(d, d)
        self.w_out = TernaryLinear(d, d)
        self.norm2 = RMSNorm(d)
        self.ffn = TernarySwiGLU(d, cfg.d_ffn)
        self.drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()

    def forward(
        self, x: torch.Tensor, state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # --- recurrent mixing branch ---
        r = self.norm1(x)
        r = r + self.dwconv(r)  # local byte context
        g = torch.sigmoid(self.w_gate(r))
        v = self.w_value(r)
        s, new_state = diagonal_recurrence(g, v, state)
        # gated output: gate the recurrent state by the input projection
        mixed = self.w_out(r * F.silu(s))
        x = x + self.drop(mixed)
        # --- FFN branch ---
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x, new_state

    def forward_step(
        self, x_t: torch.Tensor, rec_state: torch.Tensor, conv_state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single-token inference step.
        x_t: (B, D)
        rec_state: (B, D)
        conv_state: (B, D, K-1)
        """
        r = rms_norm(x_t, self.norm1.weight, self.norm1.eps)
        conv_out, new_conv_state = self.dwconv.forward_step(r, conv_state)
        r = r + conv_out
        g = torch.sigmoid(self.w_gate(r))
        v = self.w_value(r)
        s = (1.0 - g) * rec_state + g * v
        mixed = self.w_out(r * F.silu(s))
        x_t = x_t + mixed
        x_t = x_t + self.ffn(self.norm2(x_t))
        return x_t, s, new_conv_state


class TDRNet(nn.Module):
    def __init__(self, cfg: TDRConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TDRBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        if cfg.tie_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        # report
        self.n_params = sum(p.numel() for p in self.parameters())

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        states: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[torch.Tensor]]:
        """
        idx: (B, T) byte ids
        targets: (B, T) optional targets for loss
        states: optional list of per-layer recurrent states
        Returns: (logits, loss, new_states)
        """
        b, t = idx.shape
        x = self.embed(idx)  # (B,T,D)

        new_states = []
        for i, block in enumerate(self.blocks):
            st = states[i] if states is not None else None
            x, ns = block(x, st)
            new_states.append(ns)

        x = self.norm_f(x)
        if self.lm_head is None:
            logits = F.linear(x, self.embed.weight)
        else:
            logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, new_states

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        top_k: int = 40,
    ) -> torch.Tensor:
        """
        Autoregressive generation with constant-memory recurrent state.
        idx: (B, T) prompt byte ids
        """
        self.eval()
        b, t = idx.shape
        device = idx.device
        d = self.cfg.d_model
        k = self.cfg.conv_kernel

        # Initialize states by running the prompt through the model (prefill)
        # For simplicity we do a full forward on the prompt, then switch to step mode.
        # For a true streaming demo the step mode is used; here we just prefill.
        # Prefill: run full sequence to get states.
        x = self.embed(idx)
        rec_states = []
        conv_states = []
        for block in self.blocks:
            # run block forward to get final recurrent state
            r = block.norm1(x)
            r_conv = r + block.dwconv(r)
            g = torch.sigmoid(block.w_gate(r_conv))
            v = block.w_value(r_conv)
            s_seq, rec_state = diagonal_recurrence(g, v, None)
            mixed = block.w_out(r_conv * F.silu(s_seq))
            x = x + mixed
            x = x + block.ffn(block.norm2(x))
            rec_states.append(rec_state)
            # build conv state from the last k-1 inputs of r
            # r is (B,T,D); conv expects (B,D,K-1)
            if t >= k - 1:
                conv_state = r[:, -(k - 1):, :].transpose(1, 2).contiguous()
            else:
                pad = torch.zeros(b, k - 1 - t, d, device=device, dtype=r.dtype)
                conv_state = torch.cat([pad, r], dim=1).transpose(1, 2).contiguous()
            conv_states.append(conv_state)

        # get logits for last position
        x_last = self.norm_f(x[:, -1, :])
        if self.lm_head is None:
            logits = F.linear(x_last, self.embed.weight)
        else:
            logits = self.lm_head(x_last)

        out = idx
        for _ in range(max_new_tokens):
            logits = logits / max(temperature, 1e-6)
            if top_k is not None and top_k > 0:
                vtop, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < vtop[:, [-1]]] = float('-inf')
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)  # (B,1)
            out = torch.cat([out, next_tok], dim=1)

            # step
            x_t = self.embed(next_tok[:, 0])  # (B,D)
            for i, block in enumerate(self.blocks):
                x_t, rec_states[i], conv_states[i] = block.forward_step(
                    x_t, rec_states[i], conv_states[i]
                )
            x_last = self.norm_f(x_t)
            if self.lm_head is None:
                logits = F.linear(x_last, self.embed.weight)
            else:
                logits = self.lm_head(x_last)

        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def estimate_ternary_bytes(self) -> int:
        """Estimate packed ternary size (2 bits per weight) + fp32 scales."""
        total = 0
        for name, p in self.named_parameters():
            if p.dim() == 2 and 'embed' not in name:
                # ternary: 2 bits per weight + one fp32 scale per output channel
                total += math.ceil(p.numel() * 2 / 8) + p.shape[0] * 4
            else:
                # keep as fp32 (norms, embeddings, conv)
                total += p.numel() * 4
        return total


def build_model(size: str = "small") -> TDRNet:
    configs = {
        "tiny": TDRConfig(d_model=128, n_layers=4, d_ffn=256, conv_kernel=4),
        "small": TDRConfig(d_model=256, n_layers=6, d_ffn=512, conv_kernel=4),
        "medium": TDRConfig(d_model=384, n_layers=8, d_ffn=768, conv_kernel=4),
    }
    if size not in configs:
        raise ValueError(f"Unknown size {size}. Choose from {list(configs)}")
    return TDRNet(configs[size])
