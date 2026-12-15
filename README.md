# new-ai — Ultra-low-latency SLMs for CPU-only mobile ARM

Invent → Make → Test → Iterate engine for radically novel Small Language Models
targeting ARMv9/NEON smartphone CPUs, using **native ARM64 GitHub Actions runners**
as a parallel 10-minute experiment matrix.

## Layout
- `slm/` — training: byte-level TinyStories, 5 architectures (see `slm/common.py:SPECS`)
  - `dense` — control (L=6, d=256, SwiGLU, tied head, ~5.18M params)
  - `ternary` — A1: BitNet-style {+1,0,-1} weights, 2-bit packed, multiply-free decode
  - `ssm` — A4: input-modulated oscillatory rotation state-space (no attention, O(1) state)
  - `conv` — A7: temporal circulant mixer (depthwise causal FIR, O(K·d) params)
  - `mtp` — A10: dense trunk + k=3 multi-token heads (amortize weight reads)
- `runner/` — standalone C++ NEON benchmark (`-march=armv8.2-a+dotprod+i8mm`):
  int8 GEMV (vdot), ternary unpack GEMV (vqtbl1q+vdot), SSM scan, conv ring, batched
  MTP trunk; measures decode tok/s, prefill ms, peak RSS, writes greedy samples.
- `scripts/` — `score.py` (coherence gates + metrics merge), `parity.py` (torch↔C++ top-5 check)
- `experiments/` — `LEADERBOARD.md`, `logs/<wave>/<idea>/` (metrics.json, samples, bin)
- `.github/workflows/` — `probe.yml` (env check), `wave.yml` (5-way matrix, 10-min cap)

## Gates (Turn-1 spec)
V: `val_ppl_q ≤ 0.99 × dense control` · T: `≥ 35 tok/s decode` · R: `≤ 400 MB RSS`
· C: coherence (no 4-gram run ≥6, distinct-2 ≥0.75, sentences) · N: novel mechanism
· param-match ±5% enforced at train start.

## Run a wave
```bash
gh workflow run wave.yml -f wave=1        # dispatch matrix (ARM64)
gh run download <run_id> -n w1-dense ...  # pull artifacts
```
Local smoke: `python -m slm.train --idea dense --deadline-s 30 ...` then
`./runner/slm_bench --model .../model.bin --prompts .../prompts.txt`.
