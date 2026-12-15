# Final report — byte-level SLM experiment program (waves 1–7)

## Outcome

**Champion: `haltwin`** — a 2-layer, d=256, int8 byte-level transformer that
combines three independently-derived ideas (hash-routed MoE, hash-gated
selective depth, span-capped attention):

- **0.904× control perplexity** at equal wall-clock (2.845 vs 3.148, wave 7),
- **0.956× at equal tokens** (>3 % sample-efficiency win; base moe-halt
  confirmed at 0.962× across two seeds),
- **9 127 tok/s decode** (2.4× the dense control in the same wave),
- 15 MB peak RSS (budget 400 MB), 5.33 M model bytes,
- all coherence gates pass (sentences ✓, distinct-2 0.917, no 4-gram run >1),
- NLL 0.91× control (budget 2.5×).

The base (moe-halt) reproduced at 0.900× / 0.905× across two seeds with an
identical equal-token ratio of 0.962× — the win is not seed luck.

## How the program ran

Seven waves, each dispatched by pushing `experiments/IDEAS` + bumping
`experiments/WAVE`, executed by CI (train → C++ benchmark → coherence score →
results commit). Every wave kept ≥50 % genuinely novel ideas plus one wild
slot, and closed with a short post-mortem that seeded the next wave's
hypotheses.

Engineering rules enforced throughout: no stubs; compile + smoke before any
dispatch; Python↔C++ numerical parity at a tiny test (n=4) and n=32 before
trusting any benchmark; broken functions rewritten, not patched; param gate
±5 % vs control; perplexity reported at equal tokens, equal wall-clock, and
equal inference bytes/token; any win under 3 % required a second seed.

## The hypothesis trail

| wave | learned |
|---|---|
| 1 | harness validated (dense 3 893 tok/s); ternary/conv/ssm scrapped; mtp +7.8 % speed at −2.5 % ppl (later dropped on reliability) |
| 2 | MoE with hash routing (moe2 0.908×) — first real win; halting/hybrid/kvfree families died |
| 3 | **selective depth** (moe-halt 0.895×): re-applying the same expert bank per token beats uniform depth; headroute survived ppl but failed floors |
| 4 | **learned routing** (routelearn 0.926× beats hash 0.904× at 33 % less data); **ssm+MoE chimera** (ssmmoe 0.967×); windowskip component (+65 % speed, ppl-neutral); layerroute's static-attractor death → all future per-token skips must mix position |
| 5 | fusions of survivors failed: halting truncates *learned* routing (1.003×) and halves SSM state quality (1.013×); whole-attention skip too costly (1.230×). Halting pays only for **redundant** compute |
| 6 | second seeds: moe-halt confirmed (0.905×), routelearn's equal-token claim died (seed luck); wild confidence-gating failed (1.041×); **haltwin = champion**: span cap and selective depth compose orthogonally |
| 7 | corrective retrain after fixing MoEBlock's missing windowskip (the w6 champion was trained without its span cap while the runner applied it): **haltwin 0.904× / 0.956× equal-token / 9 127 tok/s, all gates ✓** |

## Deliverables

- **Champion model**: `best_model/` (model.bin + metrics + prompts + samples),
  spec `haltwin` in `slm/common.py`.
- **CLI demo**: `python -m scripts.demo --prompt "..." --gen 256`
  (byte-encodes the prompt, runs the C++ runner, prints text + speed).
- **Benchmarks**: `BENCHMARKS.md` (gates, three-view results, roofline,
  full candidate ledger); per-wave logs in `experiments/logs/w1..w6/`;
  running ledger + post-mortems in `experiments/LEADERBOARD.md`.
- **Runner**: `runner/slm_bench` — int8 byte-level inference at 7.7k tok/s,
  15 MB RSS.

## Honest limitations

- Absolute quality is low (ppl ≈ 2.9 on byte-level TinyStories) — this program
  optimized *relative* wins under a fixed 380 s training budget on 4 threads.
- Decode tok/s varies ±20 % between CI waves (shared runners); within-wave
  ratios are the trustworthy numbers, and the champion's +23 % over its base
  was measured in a single wave.
- The sentences gate is evaluated on 4 samples and flips with seed luck
  (moe-halt seed 2 failed it while seed 1 passed); haltwin passed.
- Equal-token ratios interpolate an 8-point eval curve; dense-vs-champion gaps
  of <1 % should be read as ties.
- The champion is a 2-layer model; depth-6 controls were used for gate
  baselines, so the comparison is at matched parameter count (±2.5 %), not
  matched depth.

## Reproduce

```bash
make -C runner
PYTHONPATH=. python -m slm.train --idea haltwin --data-dir data \
    --out best_model --deadline-s 380 --batch 32 --seq 128 --seed 1234
PYTHONPATH=. python -m scripts.demo
PYTHONPATH=. python scripts/parity.py --model best_model/model.bin \
    --prompts best_model/prompts.txt --prompt-n 4
```
