"""Core low-bit and ARM-CPU-friendly operators for TernaWave."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (fast on ARM NEON, no mean subtraction)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


def fast_wht_block(x: torch.Tensor, block_size: int = 16) -> torch.Tensor:
    """Fast normalized Walsh-Hadamard Transform along the last dimension in blocks.

    Uses only additions and subtractions (butterfly stages), making it multiplier-free
    on ARM64 NEON while spreading activation outliers evenly across channels before
    8-bit quantization.
    """
    orig_shape = x.shape
    d = orig_shape[-1]
    assert d % block_size == 0, f"dim {d} must be divisible by block_size {block_size}"
    assert (block_size & (block_size - 1)) == 0, "block_size must be a power of 2"

    h = x.reshape(*orig_shape[:-1], d // block_size, block_size)
    step = 1
    while step < block_size:
        h = h.reshape(*orig_shape[:-1], d // block_size, block_size // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.stack((a + b, a - b), dim=-2).reshape(*orig_shape[:-1], d // block_size, block_size)
        step *= 2

    scale = 1.0 / math.sqrt(block_size)
    return (h * scale).reshape(orig_shape)


def quantize_activations_int8_ste(x: torch.Tensor) -> torch.Tensor:
    """Per-token symmetric absmax INT8 activation quantization with STE."""
    # Scale per token along last dimension: max(|x|) / 127
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
    x_q = (x / scale).round().clamp(-128.0, 127.0) * scale
    return x + (x_q - x).detach()


def quantize_weights_ternary_ste(
    w: torch.Tensor, per_row_scale: bool = True
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1.58-bit ternary weight quantization {-1, 0, +1} with AbsMean scaling and STE.

    Returns:
        w_ste: differentiable quantized weight for forward/backward
        w_trits: detached ternary values in {-1, 0, +1}
        scale: per-row (out, 1) or scalar absmean scale
    """
    if per_row_scale:
        scale = w.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)
    else:
        scale = w.abs().mean().clamp(min=1e-5)

    w_trits = (w / scale).round().clamp(-1.0, 1.0)
    w_q = w_trits * scale
    w_ste = w + (w_q - w).detach()
    return w_ste, w_trits.detach(), scale.detach()


class BitLinear(nn.Module):
    """Unified Linear / 1.58-bit Ternary BitLinear layer with optional Fast WHT.

    Supports:
      - quant_mode="fp32": standard full-precision linear layer
      - quant_mode="ternary_158": 1.58-bit {-1, 0, +1} weights + INT8 per-token activations
      - per_row_scale: per-output-channel absmean scaling (only 0.06 bits/wt overhead!)
      - use_wht: block Walsh-Hadamard transform before INT8 quantization
      - quant_alpha: progressive QAT blending factor in [0.0, 1.0]
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        quant_mode: str = "ternary_158",
        per_row_scale: bool = True,
        use_wht: bool = False,
        wht_block_size: int = 16,
        pre_norm: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.quant_mode = quant_mode
        self.per_row_scale = per_row_scale
        self.use_wht = use_wht and (in_features % wht_block_size == 0)
        self.wht_block_size = wht_block_size
        self.quant_alpha: float = 1.0

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.norm = RMSNorm(in_features) if (pre_norm and quant_mode == "ternary_158") else None

        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.norm is not None:
            x = self.norm(x)

        if self.use_wht:
            x = fast_wht_block(x, self.wht_block_size)

        if self.quant_mode == "fp32" or self.quant_alpha <= 0.0:
            return F.linear(x, self.weight, self.bias)

        x_q = quantize_activations_int8_ste(x)
        w_q, _, _ = quantize_weights_ternary_ste(self.weight, self.per_row_scale)

        if self.quant_alpha < 1.0:
            a = self.quant_alpha
            x_eff = (1.0 - a) * x + a * x_q
            w_eff = (1.0 - a) * self.weight + a * w_q
            return F.linear(x_eff, w_eff, self.bias)

        return F.linear(x_q, w_q, self.bias)

    @torch.no_grad()
    def export_ternary(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (int8 trits in {-1,0,+1}, float32 per-row scales)."""
        _, trits, scale = quantize_weights_ternary_ste(self.weight, self.per_row_scale)
        if not self.per_row_scale:
            scale = scale.expand(self.out_features, 1).contiguous()
        return trits.to(torch.int8), scale.squeeze(-1).to(torch.float32)

    @torch.no_grad()
    def weight_zero_fraction(self) -> float:
        if self.quant_mode != "ternary_158":
            return 0.0
        _, trits, _ = quantize_weights_ternary_ste(self.weight, self.per_row_scale)
        return float((trits == 0).float().mean().item())


class TrackedReLU2(nn.Module):
    """Squared ReLU activation that tracks exact-zero activation sparsity."""

    def __init__(self):
        super().__init__()
        self.last_sparsity: float = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(x).pow(2)
        if not self.training:
            self.last_sparsity = float((out == 0).float().mean().item())
        return out
