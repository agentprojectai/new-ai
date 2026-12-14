# PulseLM / TDR-Net

A small, from-scratch **byte-level language model** designed to run on **smartphone-class ARM CPUs (CPU-only)**.

This repo contains:
- a novel architecture (**TDR-Net**: Ternary Diagonal Recurrence Network),
- a tiny baseline transformer for comparison,
- a training script with a hard time cap (CI-friendly),
- a compact ternary export format (`.td01`),
- a small **C inference runtime** for ARM64,
- GitHub Actions workflows that train + benchmark on ARM runners and save logs/results back into the repo.

> Status: research prototype. The goal is a real, runnable, phone-oriented small LM with an honest benchmark trail — not a frontier model.

## The idea (novel co-design)

**TDR-Net** combines four choices that fit phone CPU constraints:

1. **Byte-level (vocab = 256)**  
   No tokenizer, no merge tables, no Unicode edge cases. Input/output is raw bytes.

2. **Diagonal linear recurrence (MinGRU-style) instead of attention**  
   State update per channel:
   `s_t = (1 - g_t) * s_{t-1} + g_t * v_t`  
   This gives **O(1) work per generated token** and **constant memory** (no KV cache that grows with context). For on-device streaming generation this is the right default.

3. **Ternary weights for projections (BitNet-style, STE training)**  
   Linear projections are quantized to `{-1, 0, +1}` with a per-channel scale.  
   The C runtime uses this directly: the inner loop is add/sub, not multiply-by-weight. It also shrinks model size (~1 byte/weight in the demo export, 2-bit packing possible).

4. **Depthwise causal conv for local byte n-grams**  
   A tiny depthwise conv (k=4) gives cheap local context (like `th`, `ing`, punctuation patterns) before the recurrence mixes information over time.

### Architecture

```
bytes (0..255)
  -> embedding (256 x D)
  -> N x TDR Block:
       RMSNorm
       depthwise causal conv1d (k=4)            # local byte patterns
       g = sigmoid(Wg * x)                      # ternary projection
       v = Wv * x                               # ternary projection
       s_t = (1-g_t)*s_{t-1} + g_t*v_t          # diagonal recurrence (constant memory)
       out = Wo * (silu(s_t) * x)               # ternary projection
       residual
       RMSNorm
       SwiGLU FFN (ternary)                     # channel mixing
       residual
  -> RMSNorm -> tied LM head
```

### Why this is phone-friendly

| Phone CPU constraint | TDR-Net response |
|---|---|
| No GPU / CPU only | Pure CPU ops, no CUDA assumptions |
| Small RAM / bandwidth | Tiny model (0.6M–4.5M params), ternary weights, no KV cache |
| ARM64/NEON SIMD | Simple loops over contiguous arrays; compiler can auto-vectorize |
| Latency matters | O(1) per token decode, constant state |
| Deployment simplicity | Byte-level, no tokenizer; single-file C runtime |

## Repo layout

```
.
├── src/
│   ├── tdr_net.py              # TDR-Net model (PyTorch reference)
│   ├── baseline_transformer.py # tiny byte-transformer baseline
│   ├── train.py                # training (hard time cap, JSON metrics)
│   ├── bench.py                # Python inference benchmark
│   └── export.py               # export to .td01 for C runtime
├── runtime/
│   ├── tdr_infer.c             # single-file C inference runtime
│   └── Makefile
├── data/
│   └── tinyshakespeare.txt     # small bundled corpus (public domain)
├── docs/
│   └── IDEA.md                 # brainstorm / design notes
├── results/                    # CI logs + metrics (committed by Actions)
└── .github/workflows/
    └── train-bench.yml         # trains + benchmarks on ARM/x64 runners
```

## Quick start (local)

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Train (hard 8-minute cap)
python src/train.py --model tdr --size tiny --data data/tinyshakespeare.txt --out results/local/tdr-tiny --max-minutes 8

# Benchmark (Python)
python src/bench.py --sizes tiny,small --threads 1 --out results/local/bench

# Export for C runtime
python src/export.py --checkpoint results/local/tdr-tiny/best.pt --out results/local/tdr-tiny/model.td01

# Build + run C runtime
cd runtime && make && ./tdr_infer ../results/local/tdr-tiny/model.td01 "ROMEO:" 200 0.8 40
```

## CI / ARM benchmarking

The workflow [`.github/workflows/train-bench.yml`](.github/workflows/train-bench.yml) runs on:

- `ubuntu-24.04-arm` (ARM64 Linux, primary phone-class ISA target)
- `ubuntu-22.04-arm` (ARM64 Linux)
- `ubuntu-24.04` (x64 baseline)
- `macos-14` (ARM64 Apple Silicon)

Each training/test step has a **10-minute timeout**. Results and logs are committed back into [`results/`](results/).

## Results

See [`results/`](results/) for committed CI outputs (metrics, samples, benchmark tables, system info, C runtime logs).

## Notes / honesty

- This is a **small** model trained on a tiny corpus (Tiny Shakespeare) under a tight compute budget. It will produce character/word-level Shakespeare-ish noise, not coherent answers.
- The point is the **architecture + on-device systems tradeoff** (constant-memory recurrence, ternary weights, ARM-friendly runtime) and a reproducible benchmark trail.
- Next steps: better data mix, longer training, 2-bit packed weights, NEON-optimized ternary kernel, int8 activations, on-device Android/iOS demo app.
