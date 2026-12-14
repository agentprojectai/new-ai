"""Unified TernaWave & Baseline Small Language Model architectures."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import (
    DenseFFN,
    LoRAAdapter,
    MicroMoEFFN,
    SlidingWindowMQA,
    WaveMix,
    precompute_rope_freqs,
)
from .ops import BitLinear, RMSNorm


@dataclass
class TernaWaveConfig:
    name: str = "ternawave_hybrid"
    vocab_size: int = 4096
    max_seq_len: int = 256
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 1
    window_size: Optional[int] = 128
    # Sequence mixer layout: "transformer" (all attn), "pure_wave" (all WaveMix),
    # "hybrid_1_1" (W, A, W, A...), "hybrid_2_1" (W, W, A...), or "hybrid_3_1" (W, W, W, A...)
    mixer_layout: str = "hybrid_2_1"
    conv_kernel: int = 4
    gate_bottleneck: int = 0  # WaveMix-V2 bottleneck recurrence gate dim (0 = full d_model)
    # FFN configuration: "swiglu", "relu2", "gated_relu2", "micro_moe"
    ffn_type: str = "swiglu"
    d_ff: int = 688
    # Micro-MoE settings
    moe_n_experts: int = 8
    moe_top_k: int = 2
    moe_d_shared: int = 256
    moe_d_exp: int = 192
    moe_aux_coef: float = 0.01
    # Quantization settings
    quant_mode: str = "ternary_158"  # "fp32" or "ternary_158"
    per_row_scale: bool = True
    use_wht: bool = False
    wht_block_size: int = 16
    # Weight-shared recursive depth
    recursive_share: bool = False
    recursive_lora_rank: int = 8
    # Weight tying between embedding and lm_head (saves ~1M params on small models)
    tie_embeddings: bool = True

    def layer_types(self) -> List[str]:
        if self.mixer_layout == "transformer":
            return ["attn"] * self.n_layers
        elif self.mixer_layout == "pure_wave":
            return ["wave"] * self.n_layers
        elif self.mixer_layout == "hybrid_1_1":
            return ["attn" if (i + 1) % 2 == 0 else "wave" for i in range(self.n_layers)]
        elif self.mixer_layout == "hybrid_2_1":
            return ["attn" if (i + 1) % 3 == 0 else "wave" for i in range(self.n_layers)]
        elif self.mixer_layout == "hybrid_3_1":
            return ["attn" if (i + 1) % 4 == 0 else "wave" for i in range(self.n_layers)]
        else:
            raise ValueError(f"Unknown mixer_layout: {self.mixer_layout}")


def get_preset_config(preset: str, **overrides) -> TernaWaveConfig:
    """Return scientifically matched configs for Iteration 1 architecture shootout."""
    presets: Dict[str, dict] = {
        "baseline_transformer_fp32": dict(
            name="baseline_transformer_fp32",
            mixer_layout="transformer",
            n_kv_heads=2,
            window_size=None,
            ffn_type="swiglu",
            d_ff=688,
            quant_mode="fp32",
        ),
        "bitnet_transformer_158": dict(
            name="bitnet_transformer_158",
            mixer_layout="transformer",
            n_kv_heads=2,
            window_size=None,
            ffn_type="swiglu",
            d_ff=688,
            quant_mode="ternary_158",
        ),
        "ternawave_hybrid": dict(
            name="ternawave_hybrid",
            mixer_layout="hybrid_2_1",
            n_kv_heads=1,
            window_size=128,
            ffn_type="swiglu",
            d_ff=688,
            quant_mode="ternary_158",
        ),
        "ternawave_sparse_relu2": dict(
            name="ternawave_sparse_relu2",
            mixer_layout="hybrid_2_1",
            n_kv_heads=1,
            window_size=128,
            ffn_type="relu2",
            d_ff=1024,  # 2-matrix ReLU^2 iso-param with 3-matrix SwiGLU(688)
            quant_mode="ternary_158",
        ),
        "ternawave_gated_relu2": dict(
            name="ternawave_gated_relu2",
            mixer_layout="hybrid_2_1",
            n_kv_heads=1,
            window_size=128,
            ffn_type="gated_relu2",
            d_ff=688,
            quant_mode="ternary_158",
        ),
        "ternawave_cache_moe": dict(
            name="ternawave_cache_moe",
            mixer_layout="hybrid_2_1",
            n_kv_heads=1,
            window_size=128,
            ffn_type="micro_moe",
            moe_n_experts=8,
            moe_top_k=2,
            moe_d_shared=256,
            moe_d_exp=192,
            quant_mode="ternary_158",
        ),
        "ternawave_hadamard": dict(
            name="ternawave_hadamard",
            mixer_layout="hybrid_2_1",
            n_kv_heads=1,
            window_size=128,
            ffn_type="swiglu",
            d_ff=688,
            quant_mode="ternary_158",
            use_wht=True,
            wht_block_size=16,
        ),
        "ternawave_recursive": dict(
            name="ternawave_recursive",
            mixer_layout="hybrid_2_1",
            n_kv_heads=1,
            window_size=128,
            ffn_type="swiglu",
            d_ff=688,
            quant_mode="ternary_158",
            recursive_share=True,
            recursive_lora_rank=8,
        ),
    }
    if preset not in presets:
        raise ValueError(f"Unknown preset '{preset}'. Available: {list(presets.keys())}")
    cfg_dict = dict(presets[preset])
    cfg_dict.update(overrides)
    return TernaWaveConfig(**cfg_dict)


class TernaWaveBlock(nn.Module):
    def __init__(self, cfg: TernaWaveConfig, layer_type: str):
        super().__init__()
        self.layer_type = layer_type
        self.norm1 = RMSNorm(cfg.d_model)
        self.norm2 = RMSNorm(cfg.d_model)

        if layer_type == "attn":
            self.mixer = SlidingWindowMQA(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads,
                window_size=cfg.window_size,
                quant_mode=cfg.quant_mode,
                per_row_scale=cfg.per_row_scale,
                use_wht=cfg.use_wht,
                wht_block_size=cfg.wht_block_size,
            )
        elif layer_type == "wave":
            self.mixer = WaveMix(
                d_model=cfg.d_model,
                conv_kernel=cfg.conv_kernel,
                gate_bottleneck=cfg.gate_bottleneck,
                quant_mode=cfg.quant_mode,
                per_row_scale=cfg.per_row_scale,
                use_wht=cfg.use_wht,
                wht_block_size=cfg.wht_block_size,
            )
        else:
            raise ValueError(f"Unknown layer_type: {layer_type}")

        if cfg.ffn_type == "micro_moe":
            self.ffn = MicroMoEFFN(
                d_model=cfg.d_model,
                d_shared=cfg.moe_d_shared,
                d_exp=cfg.moe_d_exp,
                n_experts=cfg.moe_n_experts,
                top_k=cfg.moe_top_k,
                aux_loss_coef=cfg.moe_aux_coef,
                quant_mode=cfg.quant_mode,
                per_row_scale=cfg.per_row_scale,
                use_wht=cfg.use_wht,
                wht_block_size=cfg.wht_block_size,
            )
        else:
            self.ffn = DenseFFN(
                d_model=cfg.d_model,
                d_ff=cfg.d_ff,
                ffn_type=cfg.ffn_type,
                quant_mode=cfg.quant_mode,
                per_row_scale=cfg.per_row_scale,
                use_wht=cfg.use_wht,
                wht_block_size=cfg.wht_block_size,
            )

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        norm1: Optional[RMSNorm] = None,
        norm2: Optional[RMSNorm] = None,
        adapter1: Optional[LoRAAdapter] = None,
        adapter2: Optional[LoRAAdapter] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n1 = norm1 if norm1 is not None else self.norm1
        n2 = norm2 if norm2 is not None else self.norm2

        h1 = n1(x)
        m_out = self.mixer(h1, rope_cos, rope_sin)
        if adapter1 is not None:
            m_out = m_out + adapter1(h1)
        x = x + m_out

        h2 = n2(x)
        f_out, aux_loss = self.ffn(h2)
        if adapter2 is not None:
            f_out = f_out + adapter2(h2)
        x = x + f_out
        return x, aux_loss


class TernaWaveLM(nn.Module):
    """Small Language Model optimized for smartphone ARM64 CPU-only inference."""

    def __init__(self, cfg: TernaWaveConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        ltypes = cfg.layer_types()
        if cfg.recursive_share:
            # Share blocks across 2 loops over (n_layers // 2) unique blocks!
            assert cfg.n_layers % 2 == 0, "recursive_share requires even n_layers"
            half = cfg.n_layers // 2
            self.blocks = nn.ModuleList([TernaWaveBlock(cfg, ltypes[i]) for i in range(half)])
            # Distinct lightweight norms and rank-r LoRA adapters per logical layer
            self.step_norm1 = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(cfg.n_layers)])
            self.step_norm2 = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(cfg.n_layers)])
            self.step_adapter1 = nn.ModuleList(
                [LoRAAdapter(cfg.d_model, cfg.recursive_lora_rank) for _ in range(cfg.n_layers)]
            )
            self.step_adapter2 = nn.ModuleList(
                [LoRAAdapter(cfg.d_model, cfg.recursive_lora_rank) for _ in range(cfg.n_layers)]
            )
        else:
            self.blocks = nn.ModuleList([TernaWaveBlock(cfg, lt) for lt in ltypes])
            self.step_norm1 = None
            self.step_norm2 = None
            self.step_adapter1 = None
            self.step_adapter2 = None

        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

        head_dim = cfg.d_model // cfg.n_heads
        cos, sin = precompute_rope_freqs(head_dim, cfg.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def set_quant_alpha(self, alpha: float) -> None:
        for m in self.modules():
            if isinstance(m, BitLinear):
                m.quant_alpha = float(alpha)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        x = self.tok_emb(input_ids)
        total_aux = x.new_zeros(())

        if self.cfg.recursive_share:
            half = len(self.blocks)
            for step in range(self.cfg.n_layers):
                blk = self.blocks[step % half]
                x, aux = blk(
                    x,
                    self.rope_cos,
                    self.rope_sin,
                    norm1=self.step_norm1[step],
                    norm2=self.step_norm2[step],
                    adapter1=self.step_adapter1[step],
                    adapter2=self.step_adapter2[step],
                )
                total_aux = total_aux + aux
        else:
            for blk in self.blocks:
                x, aux = blk(x, self.rope_cos, self.rope_sin)
                total_aux = total_aux + aux

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss = ce + total_aux
        return logits, loss, total_aux

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int = 40,
    ) -> torch.Tensor:
        self.eval()
        idx = input_ids
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_seq_len :]
            logits, _, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_tok), dim=1)
        return idx

    def architecture_stats(self) -> Dict[str, object]:
        """Compute exact parameter counts, smartphone packed RAM size, and KV/state footprint."""
        total_params = sum(p.numel() for p in self.parameters())
        ternary_params = 0
        ternary_scales = 0
        for m in self.modules():
            if isinstance(m, BitLinear) and m.quant_mode == "ternary_158":
                ternary_params += m.weight.numel()
                ternary_scales += m.out_features if m.per_row_scale else 1

        fp_params = total_params - ternary_params

        # Active params per token (account for MoE inactive experts + recursive reuse)
        inactive_moe_params = 0
        if self.cfg.ffn_type == "micro_moe":
            for blk in self.blocks:
                if isinstance(blk.ffn, MicroMoEFFN):
                    per_exp = sum(p.numel() for p in blk.ffn.experts[0].parameters())
                    inactive_moe_params += per_exp * (blk.ffn.n_experts - blk.ffn.top_k)
        active_params = total_params - inactive_moe_params

        # Smartphone deployment weight size:
        # - Ternary weights: 2 bits/weight (0.25 bytes) + FP16 per-row scales (2 bytes)
        # - Embeddings: INT8 quantized (1 byte/param) for smartphone deployment
        # - Remaining small FP params (norms, conv, router, LoRA): FP16 (2 bytes/param)
        emb_params = self.tok_emb.weight.numel()
        other_fp_params = max(0, fp_params - emb_params)
        if self.cfg.quant_mode == "fp32":
            packed_bytes = total_params * 4  # FP32 baseline
            fp16_bytes = total_params * 2
        else:
            packed_bytes = int(
                ternary_params * 0.25
                + ternary_scales * 2
                + emb_params * 1.0
                + other_fp_params * 2.0
            )
            fp16_bytes = total_params * 2

        # KV cache + recurrent state at context length 1024 (FP16)
        ltypes = self.cfg.layer_types()
        head_dim = self.cfg.d_model // self.cfg.n_heads
        ctx = 1024
        kv_bytes = 0
        for lt in ltypes:
            if lt == "attn":
                eff_len = min(ctx, self.cfg.window_size) if self.cfg.window_size else ctx
                # 2 (K and V) * n_kv_heads * eff_len * head_dim * 2 bytes (FP16)
                kv_bytes += 2 * self.cfg.n_kv_heads * eff_len * head_dim * 2
            else:
                # WaveMix state: h (d_model * 4B fp32) + conv buf ((k-1) * d_model * 4B)
                kv_bytes += self.cfg.conv_kernel * self.cfg.d_model * 4

        # Mean activation sparsity across FFN blocks (populated after eval)
        sparsities = [blk.ffn.last_sparsity for blk in self.blocks if hasattr(blk.ffn, "last_sparsity")]
        mean_act_sparsity = float(sum(sparsities) / len(sparsities)) if sparsities else 0.0

        # Mean ternary weight zero fraction
        zfracs = [m.weight_zero_fraction() for m in self.modules() if isinstance(m, BitLinear) and m.quant_mode == "ternary_158"]
        mean_wt_zeros = float(sum(zfracs) / len(zfracs)) if zfracs else 0.0

        return {
            "config": asdict(self.cfg),
            "layer_types": ltypes,
            "total_params": total_params,
            "active_params": active_params,
            "ternary_params": ternary_params,
            "fp_params": fp_params,
            "ternary_ratio": round(ternary_params / max(total_params, 1), 4),
            "packed_mobile_mb": round(packed_bytes / (1024 * 1024), 3),
            "fp16_mb": round(fp16_bytes / (1024 * 1024), 3),
            "kv_state_kb_at_1024": round(kv_bytes / 1024.0, 2),
            "mean_act_sparsity": round(mean_act_sparsity, 4),
            "mean_ternary_weight_zeros": round(mean_wt_zeros, 4),
        }
