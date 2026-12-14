# RecurBit — a phone-native language model for ARM CPU only

> A tiny LM designed from first principles for **smartphone chipsets (ARM, CPU-only)**.
> No GPU. No KV-cache growth. No 32k vocab. Weights are **ternary** (-1/0/+1, 2 bits each).
> State is a **fixed-size diagonal SSM** (16–32 KB). Inference is **O(1) memory per token**.

## Brainstorm: what did we consider?

| Idea | Verdict |
|---|---|
| Tiny dense Transformer (GPT-2 style, 10M) | Baseline. KV-cache grows with context; FP32 matmuls waste NEON. Rejected as main, kept as mental baseline. |
| BitNet 1.58-bit ternary weights | **Adopted.** Dot products become adds/subs. 2 bits/weight → ~0.6 MB for 2.4M params. Perfect for CPU. |
| Mamba / RWKV / RetNet linear attention | **Adopted (simplified).** O(n) or O(1) memory vs O(n²) attention. No growing cache. |
| Diagonal SSM state (Mamba-lite) | **Adopted.** State `d×S` (e.g. 256×16) vs full `d×d` matrix. Per-token cost O(d·S), not O(d²). |
| Byte-level vocab (259 tokens) | **Adopted.** No BPE files, no 32k×d embedding (10 MB → 66 KB). Any language works. Longer seqs, but tiny model can't use 32k vocab anyway. |
| Weight tying (embed = head) | **Adopted.** Saves ~30% params, better for tiny models. |
| Universal Transformer (shared block ×T) | Rejected for v1: ×T compute hurts phone latency more than params help. |
| Mixture-of-Depths / early exit | Future work. Adds routing complexity; v1 keeps fixed depth for predictable latency. |
| Speculative decoding (tiny draft) | Future work. Needs two models; v1 focuses on single-model efficiency. |
| Hierarchical softmax | Rejected: vocab is already 259, softmax is trivial. |
| INT4 / INT8 quantization | Complementary. Ternary (2-bit) is more aggressive; INT8 export kept as benchmark comparison. |

**Novel combination (RecurBit-1):** Ternary weights + diagonal SSM with chunkwise-parallel training / recurrent inference + byte-level vocab + tied embeddings, implemented with only NEON-friendly ops (matmul, cumsum, elementwise, RMSNorm).

## Architecture (v1)

```
tokens (bytes 0-255 + BOS/EOS/PAD = 259)
  → Embedding (259 × d, tied to head)
  → N × Block:
      x → RMSNorm → Diagonal-SSM mixer → +residual
      x → RMSNorm → SwiGLU MLP (ternary) → +residual
  → RMSNorm → logits = x @ Embedding.T
```

**Mixer (per layer):** projections `X, B, C, gate` (ternary linears).
State `h ∈ R^{H×Dh×S}` (e.g. 8×32×16 = 4096 floats = 16 KB/layer).
Update: `h_t = decay·h_{t-1} + X_t ⊗ B_t`, output `y_t = Σ_s h_t[:,s]·C_t[s]`, gated by `SiLU(gate)`.
Decay per head, clamped to [0.80, 0.99] for stability. Training uses **chunkwise parallel** form (chunk=32, cumsum inside chunk, recurrent across chunks); inference uses **single-step recurrent** form with the same math. No KV cache.

**TernaryLinear:** per-output-channel scale `s = mean(|w|)`, `w_q = clamp(round(w/s),-1,1)·s`, straight-through estimator for backward. Flag `--no-ternary` gives FP32 ablation.

**Sizes (examples):**
- `small`: d=128, layers=2, H=4, Dh=32, S=16, hidden=256 → ~0.3M params
- `medium`: d=256, layers=4, H=8, Dh=32, S=16, hidden=512 → ~2.4M params (~0.6 MB ternary-packed)
- `large`: d=384, layers=6, H=8, Dh=48, S=16, hidden=768 → ~5M params

## Why this fits phones

- **Memory:** fixed state (16 KB/layer) + weights (<1 MB packed). No cache growth → works on 2 GB RAM phones.
- **Compute:** per-token FLOPs ≈ 2·params (one pass, no ×T unrolling). Ternary → adds, not multiplies.
- **Ops:** only matmul / cumsum / elementwise / RMSNorm — all map well to ARM NEON. No large softmax, no attention over growing history.
- **Files:** no tokenizer files. Byte-level works for any language/script.

## Repo layout

```
model/recurbit.py    # architecture (parallel train + recurrent infer)
model/train.py       # training (time-capped, logs to results/)
model/benchmark.py   # phone-like CPU benchmark (latency, throughput, memory)
model/quantize.py    # ternary 2-bit packing + size report
data/download_data.py# Shakespeare (+ TinyStories sample) download
.github/workflows/   # ARM runners, timeout-minutes: 10, logs committed to results/
results/             # committed logs/metrics (text only; weights are artifacts)
```

## Quick start (local)

```bash
pip install torch numpy
python data/download_data.py
python -m model.train --config medium --steps 1500 --batch 16 --seq-len 256
python -m model.benchmark --config medium --checkpoint results/checkpoint_medium.pt
python -m model.quantize --checkpoint results/checkpoint_medium.pt
```

## GitHub Actions (compute)

- `train.yml` — `ubuntu-24.04-arm`, matrix of 4 configs in parallel, `timeout-minutes: 10` each. Logs committed to `results/`.
- `benchmark.yml` — ARM + x86 comparison, `timeout-minutes: 10`.
- `ci.yml` — smoke test on ARM, `timeout-minutes: 5`.
- Every job writes `results/*.log|*.json|*.csv|*.txt` and pushes with `[skip ci]` (retry-on-race). Weights uploaded as artifacts (not committed).

## Results

> ARM numbers will populate after the first GitHub Actions run. The following are a local **x86_64, one-thread, random-initialization smoke benchmark** (not ARM or trained-model performance); raw logs and JSON are in `results/`.

| Config | Params | Ternary bytes | Parallel tok/s (256-token batch) | Recurrent tok/s | Recurrent state |
|---|---:|---:|---:|---:|---:|
| small | 361,736 | 81,920 | 18,581 | 739 | 16 KiB |
| medium | 2,691,104 | 655,360 | 3,958 | 124 | 64 KiB |

Loss from the 3-step CI smoke is not a quality result. Meaningful training results are collected by the ARM workflow (small ternary, medium ternary, small FP32 ablation) and saved under `results/`.

## Limitations / next steps

- Byte-level needs longer context; seq 256 ≈ 50 words. Consider learned subword merging later.
- No decay learning beyond per-head scalar; per-channel decay (true Mamba) is future work.
- Ternary STE from scratch is harder to optimize than FP32; compare `--no-ternary` ablation.
- No speculative decoding, no early exit yet.
