# PulseLM: A Ternary Diagonal Recurrence Network for Smartphone CPU Inference

## Problem

Small language models are usually "small transformers". That is the wrong default for **phone CPU-only** deployment:

- **Attention cost grows with context** (`O(T)` per token with KV cache, `O(T^2)` to prefill) and the KV cache consumes memory bandwidth.
- **Transformer FFN/attention weights are memory-bandwidth bound** on mobile CPUs. Phones have modest DRAM bandwidth and small caches; loading fp16 weights dominates latency.
- **Tokenizers** add complexity and binary size and are brittle for multilingual/byte-level inputs.
- Phone CPUs (ARMv8/ARMv9) are strong at **integer/NEON SIMD** and predictable loops, weak at large floating point matmuls.

The goal is a language model architecture co-designed for the phone CPU constraint: **small, constant-memory generation, byte-level, and quantization-native**.

## Brainstormed directions (considered)

| Idea | Why it helps on phone CPU | Why not (as primary) |
|---|---|---|
| Tiny Transformer (LLaMA-style) | Well understood, good quality per FLOP | KV cache grows; attention prefill quadratic; memory-bandwidth heavy |
| Mamba/Selective SSM | O(1) per token, no KV cache | Selective scan kernel is complex; harder to implement efficiently in portable C; training trickier at tiny scale |
| Pure CNN / ByteNet | Very fast on CPU, SIMD-friendly | Limited long-range context unless very deep |
| RWKV/Griffin-style recurrence | O(1) per token, streaming | Some variants still heavy; want simplest possible recurrent core |
| 1-bit/ternary BitNet transformer | Huge memory/bandwidth win | Still has attention KV cache |
| N-gram + tiny neural hybrid | Very fast | Weak generalization, not a clean end-to-end LM |

## Novel idea: TDR-Net (Ternary Diagonal Recurrence Network)

**One-line:** a byte-level language model that mixes sequence information with a **diagonal (per-channel) linear recurrence** and uses **ternary {-1,0,+1} weights** for all projections, giving constant-memory streaming generation and a multiply-light CPU path.

### Why this combination is novel/useful

The pieces exist separately (linear recurrences / LRU / MinGRU; ternary quantization / BitNet; byte LMs). The *co-design* is the point:

1. **Byte-level (vocab=256)** — no tokenizer, no merge tables, works on any language/code/emoji bytes. This removes a whole component from on-device deployment.
2. **Diagonal linear recurrence (MinGRU-style gate)** — each channel keeps its own state `s_t = (1-g_t)*s_{t-1} + g_t*v_t`. 
   - Per-token inference is **O(d)** with constant memory (just the state vector per layer). No KV cache, no context-length-dependent cost.
   - The recurrence is *diagonal* (no dxd matrix multiply in the time step), so the runtime is just elementwise ops.
   - Cross-channel mixing happens in projections (where we can use ternary weights).
3. **Ternary weights (BitNet b1.58-style) for projections** — weights quantized to {-1,0,+1} with a per-channel absmean scale. 
   - Matmul becomes add/subtract. 
   - Model is ~2 bits/weight effective (1.58 bits theoretical) instead of 16/32.
   - A ~4M-param model is ~1 MB in ternary form (plus small scales), fitting in mobile L2/L3 cache.
4. **Depthwise causal conv for local byte n-grams** — a tiny depthwise conv (kernel=4) before the recurrence gives cheap local pattern mixing (byte n-grams like `th`, `ing`, `://`). This is SIMD-friendly and costs almost nothing.
5. **ARM-first reference runtime** — export weights to a compact binary and run with a small C runtime using NEON-friendly loops (and a plain C fallback). This proves the "runs on phone CPU" claim.

### Architecture

```
byte ids (0..255)
  -> token embedding (256 x D)
  -> [TDR Block] x N
       RMSNorm
       depthwise causal conv1d (k=4)          # local byte patterns
       gate  g = sigmoid(Wg * x)              # ternary projection
       value v = Wv * x                        # ternary projection
       state s_t = (1-g_t)*s_{t-1} + g_t*v_t  # diagonal recurrence (O(D), constant memory)
       out   o = Wo * (silu(s_t) * x_normed)  # gated output, ternary projection
       residual
       RMSNorm
       SwiGLU FFN (ternary up/gate/down)      # cross-channel compute
       residual
  -> RMSNorm
  -> tied LM head (embedding weight)
```

### Model sizes (targets)

| name | D | layers | params | ternary size | target |
|---|---:|---:|---:|---:|---|
| pulse-tiny | 128 | 4 | ~0.8M | ~0.2 MB | sanity / CI smoke |
| pulse-small | 256 | 6 | ~4.5M | ~1.1 MB | main demo |
| pulse-medium | 384 | 8 | ~14M | ~3.5 MB | stretch (if time) |

### Training recipe (CI-friendly)

- Data: small public text corpus (TinyStories subset / public-domain text), byte-level.
- Optimizer: AdamW, cosine LR.
- Ternary training: **straight-through estimator (STE)**. Keep real-valued latent weights; quantize to ternary in forward pass; gradients flow through latent weights.
- Quantization: per-output-channel absmean scaling, `w_q = round(clamp(w/scale, -1, 1))`.
- Sequence length 256, batch sized for CPU.
- Hard cap: **< 10 minutes per CI test job**.

### What we will measure

1. **Train loss** decreases (the model learns).
2. **Validation loss / perplexity** (byte-level bpc/ppl).
3. **Generation samples** (qualitative).
4. **ARM CPU inference speed** (tokens/sec) on `ubuntu-24.04-arm` GitHub Actions runner.
5. **Model size** (float vs ternary packed).
6. **RSS / memory** during inference.

### Iteration plan

1. Implement TDR-Net + baseline tiny transformer.
2. Train both on the same tiny corpus in CI (ARM runner).
3. Compare loss, size, tokens/sec, memory.
4. Iterate on the winner: tune decay init, conv size, layer count, training steps.
5. Export ternary weights + C runtime; benchmark native ARM inference.

## Success criteria

- A working byte-level LM trains end-to-end in CI in < 10 minutes.
- Runs inference on an ARM64 Linux runner (same ISA family as smartphones).
- Ternary export is materially smaller than fp32.
- Streaming generation works with constant per-token state (no KV cache growth).
- The repo contains the code, the workflow, the logs/results, and an honest report.
