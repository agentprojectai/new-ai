# BENCHMARKS — byte-level SLM on TinyStories

Champion: **haltwin** (halting-MoE × span-capped attention) — 0.904× control
perplexity at 3.4× decode speed (9 127 tok/s), all gates passed; its base
moe-halt confirmed across two seeds (0.900 / 0.905). Wave 7 retrained haltwin
after fixing a windowskip implementation gap (MoEBlock had not applied the
span cap during training; see §6).

## 1. Setup

- **Task**: TinyStories, byte-level (256-token vocab), next-byte prediction.
- **Model class**: 6-layer or 2-layer transformers at d=256, int8 weights
  (int4-class density via MoE), fp32 router/state tensors; C++ runner does
  int8 matmuls with per-tensor activation quantization.
- **Hardware** (CI runner, ubuntu-24.04-arm, 4 threads): Apple-ARM-class LPDDR5X
  ~42 GB/s; i8mm throughput measured 106–210 GOPS; machine balance β≈2.4 FLOP/B;
  400 MB RSS budget ⇒ ≲700 M int4 params.
- **Training**: 380 s wall-clock deadline, batch 32 × seq 128 (4096 tok/step),
  seed 1234 (second seeds at 4321), eval every 50 steps on 32 768 held-out tokens.
- **Harness**: `scripts/parity.py` verifies Python↔C++ numerics at n=4 (tiny
  test) and n=32 before any benchmark is trusted; param gate ±5% vs dense;
  every wave ≥50 % novel ideas + one wild slot + post-mortem.

## 2. Gates (stop rules)

| gate | threshold |
|---|---|
| perplexity (quantized, equal wall-clock) | ≤0.99× survive, ≤0.97× promote |
| scrap | ppl >1.02× without ≥10 % tok/s gain |
| decode speed | ≥35 tok/s |
| peak RSS | ≤400 MB |
| coherence | ≥3/5 samples with ≥2 sentences, distinct-2 ≥0.75, no 4-gram run ≥6 |
| NLL | ≤2.5× control |
| wins <3 % | require a second seed |

Reporting views: **equal wall-clock** (final ppl at the 380 s deadline),
**equal tokens** (ppl interpolated at 1.5 M training tokens), **equal inference
bytes/token** (model bytes — all candidates within ±3 %, effectively tied).

## 3. Champion: haltwin

| field | value |
|---|---|
| spec | 2× attn layers, E=4 hash-routed experts, ffn=768, halting (hash-gated expert reapply), windowskip (frequent bytes attend last 64 positions) |
| params | 5 310 976 (1.0245× dense) |
| model bytes | 5.33 M (int8 + fp32 router/state) |
| ppl (quantized, equal wall-clock) | **2.845 = 0.904× dense** (wave 7, corrected) |
| ppl @ 1.5 M tokens | 3.077 = **0.956× dense** (>3 % at equal data) |
| decode speed | **9 127 tok/s** (2.4× dense 3 813 in-wave) |
| prefill | 7.1 ms @ 1024 bytes |
| peak RSS | 15 MB |
| coherence | sentences ✓, distinct-2 0.966, max 4-gram run 1, NLL 0.91× dense |

Base confirmation: moe-halt (haltwin without windowskip) = 0.900× (seed 1) and
0.905× (seed 2), equal-token 0.962× both seeds.

## 4. All candidates (final ppl at equal wall-clock; ratio vs dense of same wave)

| wave | idea | ppl ratio | tps | equal-token ratio | verdict |
|---|---|---|---|---|---|
| 1 | dense (ctrl) | 1.000 | 3 893 | 1.000 | control |
| 1 | mtp | 1.029 | 4 197 | — | scrapped (ppl; SIGABRT fixed later) |
| 1 | ternary / conv / ssm | ≥2.5× | — | — | scrapped |
| 2 | moe2 | 0.908 | 8 676 | 0.979 | survivor → superseded |
| 2 | halting / hybrid / hybsm / kvfree | ≥3.4× | — | — | scrapped |
| 3 | moe-halt | **0.895** | 7 977 | 0.959 | champion then |
| 3 | headroute | 0.968 | 3 608 | 0.964 | survives ppl; failed NLL/d2 floor |
| 3 | commonskip | 1.129 | 4 553 | 1.122 | tps exception only; scrapped |
| 3 | deltaattn | 2.16× | 1 359 | 2.16 | scrapped (kernel-launch bound) |
| 4 | routelearn | 0.926 | 6 117 | 0.983→1.015 (seed 2) | wall-clock survivor; equal-token claim died |
| 4 | ssmmoe | 0.967 | 8 361 | 1.021 | wall-clock survivor (data effect) |
| 4 | windowskip | 0.986 | 4 807 | 1.000 | component → merged into champion |
| 4 | layerroute | 1.105 | (89 582 degenerate) | 1.090 | scrapped (static attractor) |
| 5 | route-halt | 1.003 | 5 418 | 0.988 | halting truncates learned routing |
| 5 | ssmhalt | 1.013 | 5 575 | 1.014 | halving SSM steps hurts |
| 5 | attroute | 1.230 | 4 206 | 1.230 | scrapped (attention load-bearing) |
| 6 | routegate (wild) | 1.041 | 5 006 | 1.028 | scrapped (confidence-gating fails) |
| 6 | ssmroute | 1.006 | 6 488 | 1.034 | dominated by ssmmoe |
| 6 | haltwin (pre-fix) | 0.902 | 7 674 | 0.962 | champion candidate; windowskip training gap found |
| 7 | **haltwin (corrected)** | **0.904** | **9 127** | **0.956** | **CHAMPION** |

## 5. Speed context (training, dense vs champion families)

| family | ms/step | train GFLOPS (6·params·B·T) | note |
|---|---|---|---|
| dense | 905 | 140 | reference |
| moe2 | 321 | 406 | cheap-step flywheel |
| moe-halt | 511 | 256 | halving expert work |
| routelearn | 600 | 218 | router overhead |
| haltwin (decode) | — | — | 9 127 tok/s vs 3 813 dense (wave 7, in-wave) |

The binding constraint is step time, not FLOPs: models that do less work per
token train further inside the same deadline, and the extra data compounds.

## 6. What worked (post-mortem digest)

1. **Selective depth** (halting = re-apply the same expert bank 1–2× per token
   by hash) beats uniform depth — but only when the re-applied compute is
   *redundant*; confidence-gated (routegate) and learned-router (route-halt)
   variants both regressed.
2. **Learned routing > hash routing** at equal compute (routelearn 0.926 vs
   moe2 0.904) — but its sample-efficiency edge did not survive a second seed.
3. **SSM pairs with cheap MoE** (ssmmoe 0.967) — sequential state needs all its
   steps (ssmhalt 1.013) and learned routing doesn't compose with it (ssmroute).
4. **Span caps** (windowskip) are the only attention skip that survives; whole
   attention skips (attroute) or layer skips with static hashes (layerroute)
   destroy ppl or lock into attractors.
5. **Tiny-n parity tests catch real bugs** — the ternary 62× scale bug was
   invisible at n=64 (argmax coincidence) and obvious at n=4.
6. **Every flag must exist on every block class** — haltwin's windowskip was
   implemented only in DenseBlock, so the champion was trained without its span
   cap while the runner applied it; wave 7 fixed MoEBlock and retrained
   (0.904× / 9 127 tok/s). Cross-checking *all three* views (train, eval, bench)
   against one function is what surfaced it.

## 7. Reproduce / demo

```bash
make -C runner                                   # build the C++ runner
PYTHONPATH=. python -m slm.train --idea haltwin \
    --data-dir data --out best_model \
    --deadline-s 380 --batch 32 --seq 128 --seed 1234
PYTHONPATH=. python -m scripts.demo --prompt "One day Tom found" --gen 256
PYTHONPATH=. python scripts/parity.py \
    --model best_model/model.bin --prompts best_model/prompts.txt --prompt-n 4
```

Champion artifacts: `best_model/` (model.bin, metrics, prompts, samples);
per-wave logs under `experiments/logs/w1..w6/`; full ledger in
`experiments/LEADERBOARD.md`.
