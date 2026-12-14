"""Novel sequence mixers, FFNs, L1-Cache Micro-MoE, and recursive blocks for TernaWave."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import BitLinear, RMSNorm, TrackedReLU2


def precompute_rope_freqs(head_dim: int, max_seq_len: int, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len).float()
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, L, D)
    seq_len = x.shape[2]
    cos = cos[:seq_len].unsqueeze(0).unsqueeze(0)
    sin = sin[:seq_len].unsqueeze(0).unsqueeze(0)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def parallel_linear_recurrence(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact Hillis-Steele parallel associative scan for h_t = a_t * h_{t-1} + b_t.

    Args:
        a: decay tensor of shape (B, L, D) with values in (0, 1)
        b: input tensor of shape (B, L, D)
    Returns:
        h: exact hidden states of shape (B, L, D) in ceil(log2(L)) vectorized steps.
    """
    seq_len = a.shape[1]
    if seq_len <= 1:
        return b

    # Compute in fp32 for numerical stability
    aa = a.float()
    bb = b.float()
    stride = 1
    while stride < seq_len:
        a_prev = aa[:, :-stride]
        b_prev = bb[:, :-stride]
        a_curr = aa[:, stride:]
        b_curr = bb[:, stride:]

        new_a = a_curr * a_prev
        new_b = a_curr * b_prev + b_curr

        aa = torch.cat((aa[:, :stride], new_a), dim=1)
        bb = torch.cat((bb[:, :stride], new_b), dim=1)
        stride *= 2

    return bb.to(b.dtype)


class SlidingWindowMQA(nn.Module):
    """1.58-bit Sliding-Window Grouped/Multi-Query Attention with QK-RMSNorm & RoPE."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int = 1,
        window_size: Optional[int] = None,
        quant_mode: str = "ternary_158",
        per_row_scale: bool = True,
        use_wht: bool = False,
        wht_block_size: int = 16,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.window_size = window_size

        lin_kw = dict(
            bias=False,
            quant_mode=quant_mode,
            per_row_scale=per_row_scale,
            use_wht=use_wht,
            wht_block_size=wht_block_size,
        )
        self.q_proj = BitLinear(d_model, n_heads * self.head_dim, **lin_kw)
        self.k_proj = BitLinear(d_model, n_kv_heads * self.head_dim, **lin_kw)
        self.v_proj = BitLinear(d_model, n_kv_heads * self.head_dim, **lin_kw)
        self.o_proj = BitLinear(d_model, d_model, **lin_kw)

        # QK-RMSNorm stabilizes low-bit 1.58-bit attention logits
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        B, L, D = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = apply_rope(q, rope_cos, rope_sin)
        k = apply_rope(k, rope_cos, rope_sin)

        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        if self.window_size is not None and self.window_size < L:
            # Causal sliding-window mask
            idx = torch.arange(L, device=x.device)
            dist = idx.unsqueeze(1) - idx.unsqueeze(0)  # (L, L)
            mask = (dist >= 0) & (dist < self.window_size)
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(attn_out)


class WaveMix(nn.Module):
    """Novel Smartphone-CPU-Optimal Sequence Mixer: Causal Short Conv + Multi-Scale RG-LRU.

    State per layer at inference is ONLY:
      - Conv ring buffer: (kernel_size - 1) * d_model floats (~3 KB)
      - Recurrent state h: d_model floats (~1 KB)
    Total: ~4 KB per layer — stays permanently pinned in a single ARM core's 64 KB L1D cache!
    All heavy projections use 1.58-bit ternary BitLinear weights.

    WaveMix-V2 (`gate_bottleneck > 0`): replaces the two full-rank d*d recurrence gate
    matrices with a shared low-rank bottleneck (`d -> r -> 2*d`), saving ~35% of mixer
    weights & compute while letting the saved budget go into wider sparse ReLU^2 FFNs!
    """

    def __init__(
        self,
        d_model: int,
        conv_kernel: int = 4,
        gate_bottleneck: int = 0,
        quant_mode: str = "ternary_158",
        per_row_scale: bool = True,
        use_wht: bool = False,
        wht_block_size: int = 16,
    ):
        super().__init__()
        self.d_model = d_model
        self.conv_kernel = conv_kernel
        self.gate_bottleneck = gate_bottleneck

        lin_kw = dict(
            bias=False,
            quant_mode=quant_mode,
            per_row_scale=per_row_scale,
            use_wht=use_wht,
            wht_block_size=wht_block_size,
        )
        # Value and output-gate branches
        self.v_proj = BitLinear(d_model, d_model, **lin_kw)
        self.g_proj = BitLinear(d_model, d_model, **lin_kw)

        if gate_bottleneck > 0:
            # WaveMix-V2 compact bottleneck recurrence gates (d -> b -> 2*d)
            self.ri_down = BitLinear(d_model, gate_bottleneck, **lin_kw)
            self.ri_up = BitLinear(gate_bottleneck, 2 * d_model, **lin_kw)
            self.r_proj = None
            self.i_proj = None
        else:
            self.ri_down = None
            self.ri_up = None
            self.r_proj = BitLinear(d_model, d_model, **lin_kw)
            self.i_proj = BitLinear(d_model, d_model, **lin_kw)

        self.o_proj = BitLinear(d_model, d_model, **lin_kw)

        # Depthwise causal conv (tiny: conv_kernel * d_model params, FP32/FP16)
        self.conv1d = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=conv_kernel,
            groups=d_model,
            padding=conv_kernel - 1,
            bias=True,
        )

        # Multi-scale log-decay parameter initialized across short/medium/long horizons
        u = torch.linspace(0.05, 0.995, d_model)
        target_sp = (-torch.log(u) / 8.0).clamp(min=1e-4)
        init_lambda = torch.log(torch.expm1(target_sp))
        self.log_decay = nn.Parameter(init_lambda)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, D = x.shape

        # 1. Value projection + causal short depthwise conv
        v = self.v_proj(x)
        v_conv = self.conv1d(v.transpose(1, 2))[..., :L].transpose(1, 2)
        v_conv = F.silu(v_conv)

        # 2. Input-dependent RG-LRU gates
        if self.gate_bottleneck > 0:
            ri = self.ri_up(F.silu(self.ri_down(v_conv)))
            r_raw, i_raw = ri.chunk(2, dim=-1)
            r = torch.sigmoid(r_raw)
            i = torch.sigmoid(i_raw)
        else:
            r = torch.sigmoid(self.r_proj(v_conv))
            i = torch.sigmoid(self.i_proj(v_conv))

        # Decay factor a_t in (0, 1) with multi-scale learnable time constants
        base_rate = 8.0 * F.softplus(self.log_decay).view(1, 1, D)
        a = torch.exp(-base_rate * r).clamp(1e-4, 0.9999)

        # Variance-preserving input injection: sqrt(1 - a^2) * (i * v_conv)
        norm_factor = torch.sqrt((1.0 - a * a).clamp(min=1e-6))
        b = norm_factor * (i * v_conv)

        # 3. Exact parallel associative scan during training / prefill
        h = parallel_linear_recurrence(a, b)

        # 4. Gated output projection
        g = F.silu(self.g_proj(x))
        return self.o_proj(h * g)


class DenseFFN(nn.Module):
    """Configurable 1.58-bit FFN supporting SwiGLU, Sparse ReLU^2, and Gated ReLU^2."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        ffn_type: str = "swiglu",
        quant_mode: str = "ternary_158",
        per_row_scale: bool = True,
        use_wht: bool = False,
        wht_block_size: int = 16,
    ):
        super().__init__()
        self.ffn_type = ffn_type
        self.d_ff = d_ff
        lin_kw = dict(
            bias=False,
            quant_mode=quant_mode,
            per_row_scale=per_row_scale,
            use_wht=use_wht,
            wht_block_size=wht_block_size,
        )

        if ffn_type == "relu2":
            # 2-matrix FFN (uses 1.5x wider d_ff for iso-parameter comparison!)
            self.w_up = BitLinear(d_model, d_ff, **lin_kw)
            self.w_gate = None
            self.w_down = BitLinear(d_ff, d_model, **lin_kw)
            self.act = TrackedReLU2()
        elif ffn_type == "gated_relu2":
            self.w_gate = BitLinear(d_model, d_ff, **lin_kw)
            self.w_up = BitLinear(d_model, d_ff, **lin_kw)
            self.w_down = BitLinear(d_ff, d_model, **lin_kw)
            self.act = TrackedReLU2()
        elif ffn_type == "swiglu":
            self.w_gate = BitLinear(d_model, d_ff, **lin_kw)
            self.w_up = BitLinear(d_model, d_ff, **lin_kw)
            self.w_down = BitLinear(d_ff, d_model, **lin_kw)
            self.act = None
        else:
            raise ValueError(f"Unknown ffn_type: {ffn_type}")

        self.last_sparsity: float = 0.0

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.ffn_type == "relu2":
            h = self.act(self.w_up(x))
        elif self.ffn_type == "gated_relu2":
            h = self.act(self.w_gate(x)) * self.w_up(x)
        else:
            h = F.silu(self.w_gate(x)) * self.w_up(x)

        if not self.training:
            self.last_sparsity = float((h == 0).float().mean().item())

        aux_loss = x.new_zeros(())
        return self.w_down(h), aux_loss


class MicroExpert(nn.Module):
    """Single L1-Cache-Resident 1.58-bit Ternary Micro-Expert (~16-32 KB total!)."""

    def __init__(
        self,
        d_model: int,
        d_exp: int,
        quant_mode: str = "ternary_158",
        per_row_scale: bool = True,
        use_wht: bool = False,
        wht_block_size: int = 16,
    ):
        super().__init__()
        lin_kw = dict(
            bias=False,
            quant_mode=quant_mode,
            per_row_scale=per_row_scale,
            use_wht=use_wht,
            wht_block_size=wht_block_size,
        )
        self.w_up = BitLinear(d_model, d_exp, **lin_kw)
        self.w_down = BitLinear(d_exp, d_model, **lin_kw)
        self.act = TrackedReLU2()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.act(self.w_up(x)))


class MicroMoEFFN(nn.Module):
    """L1-Cache-Resident Ternary Micro-MoE: 1 Shared Expert + E Routed Micro-Experts (Top-K).

    Designed specifically for ARM64 mobile CPUs:
      - Each micro-expert fits completely inside 64 KB L1D cache in 1.58-bit packed format!
      - Always-on shared expert stabilizes ternary gradients & handles universal features.
      - Top-2 routing expands total model knowledge capacity by ~4x at identical active bandwidth!
      - ReLU^2 inside every expert gives additional intra-expert zero-skip sparsity!
    """

    def __init__(
        self,
        d_model: int,
        d_shared: int,
        d_exp: int,
        n_experts: int = 8,
        top_k: int = 2,
        aux_loss_coef: float = 0.01,
        quant_mode: str = "ternary_158",
        per_row_scale: bool = True,
        use_wht: bool = False,
        wht_block_size: int = 16,
    ):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.aux_loss_coef = aux_loss_coef

        exp_kw = dict(
            quant_mode=quant_mode,
            per_row_scale=per_row_scale,
            use_wht=use_wht,
            wht_block_size=wht_block_size,
        )
        self.shared_expert = MicroExpert(d_model, d_shared, **exp_kw)
        self.experts = nn.ModuleList([MicroExpert(d_model, d_exp, **exp_kw) for _ in range(n_experts)])
        # Router stays lightweight FP32/FP16 (only d_model * n_experts params!)
        self.router = nn.Linear(d_model, n_experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.last_sparsity: float = 0.0

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        flat_x = x.reshape(-1, D)  # (N, D)
        N = flat_x.shape[0]

        # Shared always-on expert
        out = self.shared_expert(flat_x)

        # Router logits & top-k dispatch
        logits = self.router(flat_x)
        probs = F.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weights = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        # Switch-style load balancing auxiliary loss
        one_hot = F.one_hot(topk_idx, num_classes=self.n_experts).float().sum(dim=1) / self.top_k
        frac_tokens = one_hot.mean(dim=0)
        mean_prob = probs.mean(dim=0)
        aux_loss = self.aux_loss_coef * self.n_experts * (frac_tokens * mean_prob).sum()

        # Sparse dispatch to active experts
        routed_out = torch.zeros_like(flat_x)
        for e_idx, expert in enumerate(self.experts):
            # Find tokens routed to expert e_idx at any top-k slot
            mask = (topk_idx == e_idx)  # (N, top_k)
            if not mask.any():
                continue
            token_indices, slot_indices = mask.nonzero(as_tuple=True)
            e_in = flat_x[token_indices]
            e_out = expert(e_in)
            w = topk_weights[token_indices, slot_indices].unsqueeze(-1)
            routed_out.index_add_(0, token_indices, e_out * w)

        if not self.training:
            # Measure combined sparsity across shared + routed experts
            sps = [self.shared_expert.act.last_sparsity] + [e.act.last_sparsity for e in self.experts]
            self.last_sparsity = float(sum(sps) / len(sps))

        return (out + routed_out).view(B, L, D), aux_loss


class LoRAAdapter(nn.Module):
    """Tiny FP16/FP32 rank-r residual adapter used to specialize weight-shared recursive layers."""

    def __init__(self, d_model: int, rank: int = 8):
        super().__init__()
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))
