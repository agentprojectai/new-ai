# LEADERBOARD — SLM waves on native ARM64 runners

Protocol: byte-level TinyStories (first 90 MB train / full valid), same seed/data,
10-min Actions budget, `--deadline-s 380` train + C++ NEON bench (prompt 1024, gen 256,
4 prompts, greedy). Control = `dense` (L=6, d=256, ffn=768, SwiGLU, tied head,
5,184,000 params, int8 export). Challengers param-matched +/-5% (enforced at train start).
Scores are post-export (`val_ppl_q`).

Gates: V: `ppl_q <= 0.99 x control` | T: `>= 35 tok/s` | R: `<= 400 MB` |
C: coherence (no 4-gram run >=6, distinct-2 >= 0.75, sentence punct >= 0.03/word) |
N: novel mechanism. Promotion: beat Pareto frontier (>=2% ppl or >=10% tok/s, no harm).

## Wave 1 — run 49565400933 (mtp re-run 49569442104 after Yb heap-overflow fix)

| idea | status | val_ppl_q | tok/s | RSS MB | params | steps/tokens | verdict |
|------|--------|-----------|-------|--------|--------|--------------|---------|
| dense (control) | PASS | **3.152** | 3893 | 24 | 5,184,000 | 396 / 1.62M | baseline; coherence: d2=0.94, sentences not yet (1.6M byte-tokens) |
| mtp (A10, k=3) | near-miss | 3.232 | **4196** | 24 | 5,381,760 | 378 / 1.55M | V-fail by 2.5%, T-win +7.8% (<10%); heads loop into degenerate output — needs anti-loop training; KEEP as contender |
| ssm (A4 oscillatory) | starved | 4.829 | **4286** | 10 | 5,128,448 | 191 / 0.78M | fastest + smallest RSS; python T-loop made steps 2.1x slower; token-matched ppl gap only ~8% (dense@191~4.46); was AHEAD at step 100 — mutate: scripted scan (wave 2) |
| ternary (A1) | FAIL | 8.669 | 1932 | 21 | 5,184,000 | 367 / 1.50M | ppl 2.8x control across ALL checkpoints (structural, not step-count); unpack ~2x slower than vdot; 1.4MB model proves byte win but L2-resident regime = compute-bound → SCRAP wave-1 recipe |
| conv (A7 temporal circulant) | FAIL | 19.820 | 2842 | 10 | 5,420,544 | 360 / 1.47M | plateaus at ppl~20, whitespace-only samples; no attention hurts badly even at 128-token context → SCRAP |

Learnings logged: (1) 35 tok/s floor is trivial on these runners (1932-4286) — the
battle is ppl per wall-clock; (2) DRAM-bandwidth wins don't materialize at P=5M
(5MB int8 ≈ L2) — byte-shrink only pays when weights exceed cache; (3) per-step
python overhead directly costs data (ssm); (4) int8 activation quantization in the
C++ runner causes slow divergence from torch fp32 activations over long prompts
(parity top1 matches to ~32 tokens; documented, affects samples not scores).

## Wave 2 — run 49580479716 (all 6 jobs + report green on first dispatch)

| idea | params× | steps / tok | val_ppl_q | vs ctrl | tok/s | RSS MB | verdict |
|---|---|---|---|---|---|---|---|
| dense | 1.000 | 380 / 1.56M | 3.188 | 1.000 | 2890 | 25.1 | control |
| **moe2** | 1.0245 | **990 / 4.06M** | **2.896** | **0.908** | **8676** | 15.1 | **NEW CHAMPION — promote (ppl ≤0.97 gate, 3.0× tok/s)** |
| halting | 1.0006 | 237 / 0.97M | 3.478 | 1.091 | 2567 | 17.5 | scrap (slower steps: tied-ffn 2× per token, ppl >1.02 without ≥10% gain) |
| hybrid | 1.000 | 396 / 1.62M | 19.651 | 6.164 | 3304 | 25.3 | scrap (conv family dead: 3rd strike) |
| hybsm | 1.0394 | 196 / 0.80M | 4.433 | 1.391 | 3440 | 27.9 | scrap (ssm T-loop starves data; ppl way over) |
| kvfree | 0.9876 | 352 / 1.44M | 4.234 | 1.328 | 2463 | 27.6 | scrap (A30 dead: L=7 + fp32 K/V copy erases any byte-shrink speedup; byte-shrink lesson reconfirmed) |

Coherence gates (all): repetition ✓, distinct-2 ✓ (dense .917, moe2 .993),
sentences ✗ for every arch incl. control at this budget (corpus-level, needs
longer training — moe2 shows first terminal punctuation, 0.021 vs 0.006).
**Why moe2 wins**: L=2 + 1-of-4 expert active per token → step compute ~⅓
dense → 2.6× more training data in the same 380 s deadline, and decode runs
at 3× throughput. The cheap-step → more-data flywheel is the wave-2 lesson.
Param gate held for all (0.9876–1.0394). Local parity: all 10 archs top-1
MATCH (mtp @n≤32).

## Wave 3 — run 49589955222 (all 7 jobs green on first dispatch)

| idea | params× | steps / tok | val_ppl_q | vs ctrl | tok/s | RSS MB | sentences | verdict |
|---|---|---|---|---|---|---|---|---|
| dense | 1.000 | 380 / 1.56M | 3.188 | 1.000 | 3034 | 25.5 | ✗ | control |
| **moe-halt** | 1.0245 | 663 / 2.72M | **2.854** | **0.895** | 7977 | 15.3 | **✓ FIRST EVER** | **coherence champion — all gates pass (ppl ≤0.97, tps, RSS, sentences, d2 .987, rep 1)** |
| moe2 | 1.0245 | 1075 / 4.40M | 2.882 | 0.904 | **11807** | 15.3 | ✗ | throughput champion — survives |
| headroute | 1.000 | 374 / 1.53M | 3.087 | 0.968 | 3608 | 25.5 | ✗ | SURVIVE (≤0.99 gate) — A21 validated, +19% tps |
| commonskip | 1.000 | 374 / 1.53M | 3.599 | 1.129 | 4553 | 25.5 | ✗ | keep (ppl >1.02 but +50% tps ≥10% exception) — compute-skip costs ppl |
| deltaattn | 0.9961 | 222 / 0.91M | 6.987 | 2.192 | 4644 | 15.1 | ✗ | scrap (data-starved scan: 222 steps, d2 .297 repetitive) |

Why moe-halt wins: hash-gated 2× expert reapplication gives selective
depth — 663 steps (expert-2× tokens are slower) yet better ppl per token
than moe2 (0.895 at HALF moe2's data), and it is the first arch to emit
multi-sentence output (samples show capitalized sentence fragments with
periods; dense/halting-era samples had none). A6 dynamic depth × A8 routing
compose. Wave-3 learnings: (1) selective depth > uniform depth (wave-2
halting alone lost, halting-inside-moe wins); (2) head-level routing is
free quality (+19% tps, −3% ppl); (3) unconditional compute-skip trades
too much ppl (1.13×); (4) sequential-state models stay data-starved under
the deadline (deltaattn: 222 steps) — state models need cheap steps first.

## Wave 4 — run 49594987248 (all 7 jobs green on first dispatch)

| idea | params× | steps / tok | val_ppl_q | vs ctrl | tok/s | RSS MB | d2 | sentences | verdict |
|---|---|---|---|---|---|---|---|---|---|
| dense | 1.000 | 382 / 1.56M | 3.168 | 1.000 | 2923 | 25.5 | .900 | ✗ | control |
| **moe-halt** | 1.0245 | 676 / 2.77M | **2.850** | **0.900** | 8349 | 15.3 | 1.000 | **✓** | **champion — reproduces wave 3 (0.895→0.900), all gates** |
| **routelearn** | 1.0249 | 576 / 2.36M | 2.934 | **0.926** | 6117 | 15.3 | 1.000 | **✓** | **SURVIVE — learned router beats hash (0.926 vs 0.904 moe2), sentences ✓** |
| **ssmmoe** | 1.0078 | 592 / 2.42M | 3.063 | **0.967** | 8361 | 15.1 | .884 | ✗ | **SURVIVE — ssm+MoE chimera inside gate, 2.9× tps** |
| **windowskip** | 1.000 | 400 / 1.64M | 3.124 | **0.986** | 4807 | 25.5 | .644 | ✗ | **SURVIVE on ppl (+65% tps) but d2 .644 fails coherence floor — usable as component, not champion** |
| layerroute | 1.000 | 366 / 1.50M | 3.501 | 1.105 | (89582 artifact) | 25.5 | .000 | ✓* | scrap — ppl +10.5% and the reported tps was a DEGENERATE LOCK-IN |

layerroute post-mortem (important): idhash(111) & 63 == 63, so for token
111 every layer hash-bit is set → all six layers skip → state freezes at
ln_f(emb(111)) → argmax returns 111 → infinite self-loop ('oooo…' samples,
d2=0, 89582 tps = 11 µs/step of pure embedding+head). Any future
per-token skip design must mix position into the hash (hash32(tok) ^
hash32(t+1)) to break static attractors; teacher-forced training never
sees the loop because real data varies. Windowskip's cap also degrades
local diversity (d2 .644) — span limits trade coherence.

Wave-4 learnings: (1) learned top-2 routing > fixed hash at equal compute
(0.926 vs 0.904 with 33% less data); (2) ssm's slow-step problem is cured
by pairing with a cheap MoE layer (592 steps, survives gate); (3) survivor
coherence: routelearn joins moe-halt in passing the sentences gate.

## Wave 5 — dispatch plan (ideas pushed, WAVE=5)

- Slots: `dense` + **route-halt** (fusion: MoE-expert halting over router-experts),
  **ssmhalt** (fusion: MoE halting over SSM), **attroute** (wild: position-mixed
  per-token attention skip — layerroute lesson applied: skip hash mixes position,
  `hash32(tok)^hash32(t+1)`; C++/torch gate verified bit-identical). Tested but
  not dispatched: `moe8` (E=8 passes all gates — ready if a slot opens).
- Gates: param ±5% (route-halt 1.0249, ssmhalt 1.0078, attroute 1.0000, moe8 1.0008),
  parity MATCH at n=4 (tiny) and n=32 — all four verified locally; ppl ≤1.02× ctrl,
  ≥35 tok/s, ≥3/5 coherent, d2 ≥0.75, NLL ≤2.5×. Report ppl at equal tokens,
  equal wall-clock, equal bytes/token. Wins <3% → second seed next wave.

## Reporting calibration (new rules — from w3/w4 metrics; 4096 tok/step, 345 s deadline)

- Harness: dense = **905 ms/step, ~140 train GFLOPS** (6·params·B·T rule-of-thumb);
  cheap-step families: moe2 321 ms / 406 GFLOPS, moe-halt 511 ms / 256 GFLOPS,
  routelearn 600 ms / 218 GFLOPS. The flywheel is step time, not FLOPs.
- **Equal tokens (@1.5M, interpolated from eval_history)** — ratios vs dense 3.211:
  moe-halt **0.962** (>3% win holds at equal data), headroute (w3) **0.964**,
  routelearn 0.983 (**<3% → second seed required for sample-efficiency claims**;
  its equal-wall-clock win is real), ssmmoe 1.021 (its 0.967 final = more-data
  effect, NOT sample efficiency), windowskip 1.000, commonskip 1.122.
- Equal wall-clock = final ppl (all runs hit 345 s). Inference bytes all
  5.17–5.33 M (±3% → effectively tied).
- Champion standing, honest three-view lens: **moe-halt = only arch beating dense
  by >3% at BOTH equal-wall-clock (0.900) and equal-tokens (0.962)**; headroute
  qualifies on tokens (0.968/0.964) but failed the champion floor (NLL 2.99, d2 .652).
- Ternary parity bug found & fixed this session: TernaryLinear re-quantized
  record-loaded weights (1/alpha ≈ 62× error) — `prequantized` pass-through in
  dequant_records. Tiny-test (n=4) caught it; n=64 had been passing on argmax
  coincidence. Lesson: tiny-n + value-level checks, not just top1.

## Wave 5 — run 49611324776 (all 6 jobs green)

| idea | steps | tokens | ppl | ratio | tps | @1.5M tok | sentences | verdict |
|---|---|---|---|---|---|---|---|---|
| dense | 396 | 1.62M | 3.152 | ctrl | 3693 | 1.000 | ✗ (ctrl) | control |
| route-halt | 367 | 1.50M | 3.176 | 1.003 | 5418 (+47%) | 0.988 | ✓ | speed-at-parity; strictly dominated by moe-halt |
| ssmhalt | 387 | 1.59M | 3.211 | 1.013 | 5575 (+51%) | 1.014 | ✗ | dominated by ssmmoe (0.967/8361) |
| attroute | 381 | 1.56M | 3.898 | 1.230 | 4206 (+14%) | 1.230 | ✗ | **SCRAP** — attention is load-bearing |

Post-mortems (they seed wave 6):
- **route-halt**: hash-gated halting TRUNCATES learned-router specialization
  (routelearn 0.926 → 1.003). Halting pays only when the skipped compute is
  REDUNDANT (hash experts re-apply the same bank — moe-halt 0.895 < moe2 0.904)
  — not when it is SPECIFIC (a router's per-layer choice, an SSM's state step).
  → routegate: let the ROUTER's confidence decide the second iteration (wild).
- **ssmhalt**: halving SSM iterations cuts state quality (0.967 → 1.013);
  sequential state needs all its steps. ssmmoe stays the chimera survivor.
- **attroute**: whole-attention positional skip costs +23% ppl at only +14% tps;
  only span caps (windowskip) are marginally viable → haltwin tests span-cap
  on the champion instead.
- Champion standing unchanged: **moe-halt** (0.900 wall-clock / 0.962 equal-token,
  sentences ✓) — the only >3% two-view winner.

## Wave 6 — dispatch plan (second seeds + 3 novel; WAVE=6)

- Slots (6): `dense`, **moe-halt@4321** (champion second seed),
  **routelearn@4321** (REQUIRED: equal-token win 1.7% <3%),
  **routegate** (wild — confidence-gated halting: top-1 router prob <0.5 →
  2 expert iters), **haltwin** (moe-halt × windowskip — span-cap speed compound),
  **ssmroute** (ssmroute = ssmmoe × learned router — chimera + learned routing).
- Novel share: 3/5 candidates = 60% ✓; one wild slot ✓; workflow now supports
  `idea@seed` matrix entries (Resolve step + `--seed ${SEED:-1234}`).
- Local verification (new-rule tiny tests): param gates routegate 1.0249,
  haltwin 1.0245, ssmroute 1.0080 ✓; parity MATCH at n=4 AND n=32 for all three
  ✓; smokes exported (routegate 2.627, haltwin 2.161, ssmroute 2.415);
  regression n=4 on routelearn/route-halt/moe-halt/dense/ssmmoe all MATCH ✓.

## Wave 6 — run 49616318584 (all 8 jobs green; first run with idea@seed entries)

| idea | seed | steps | tokens | ppl | ratio | tps | @1.5M | r@1.5M | sent | d2 | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 1234 | 382 | 1.56M | 3.168 | 1.000 | 2991 | 3.211 | 1.000 | ✗ | .900 | control |
| moe-halt | 4321 | 621 | 2.54M | 2.868 | 0.905 | 6228 | 3.090 | 0.962 | ✗ | .960 | **champion CONFIRMED** (seed2 ≈ seed1 0.900/0.962) |
| **haltwin** | 1234 | 627 | 2.57M | **2.858** | **0.902** | **7674** | 3.088 | **0.962** | **✓** | .917 | **NEW CHAMPION — all gates pass** |
| routegate | 1234 | 341 | 1.40M | 3.299 | 1.041 | 5006 | 3.299 | 1.028 | ✗ | .982 | SCRAP (wild idea failed) |
| routelearn | 4321 | 597 | 2.45M | 3.004 | 0.948 | 6269 | 3.260 | 1.015 | ✗ | 1.000 | equal-token claim DIED (seed luck); wall-clock win stands |
| ssmroute | 1234 | 436 | 1.79M | 3.186 | 1.006 | 6488 | 3.321 | 1.034 | ✗ | .912 | dominated by ssmmoe |

Post-mortems:
- **haltwin (champion)**: span-capped attention composes cleanly with halting-MoE —
  same ppl as moe-halt (0.902 vs seed-confirmed 0.905) at +23% tps within-wave
  (7674 vs 6228), sentences gate passes, RSS 15 MB. Selective depth × span cap
  are orthogonal wins.
- **routegate (wild, failed)**: confidence-gating (top-1 p<0.5 → 2 iters) is
  WORSE than plain routelearn (1.041 vs 0.926) — halting does not pay for
  UNCERTAIN compute either. Refined law: selective depth wins only when the
  re-applied compute is REDUNDANT (same hash experts = denoising regularizer),
  not when it is extra capacity where the router disagrees.
- **routelearn@4321**: the <3% second-seed rule worked — equal-token 1.015 kills
  the sample-efficiency claim (seed-1's 0.983 was luck); the equal-wall-clock
  win (0.948, +109% tps) survives.
- **ssmroute**: learned routing does not compose with the SSM chimera (1.006 vs
  ssmmoe 0.967) — router gains are fragile; ssmmoe remains the ssm survivor.
- **moe-halt@4321**: full confirmation — 0.905 final / 0.962 equal-token vs
  seed-1's 0.900 / 0.962.

## CHAMPION: haltwin (wave 6)

- Spec: moe-halt × windowskip — 2 attn layers, E=4 hash experts, ffn=768,
  halting (hash-gated expert reapply), windowskip (frequent bytes attend only
  last 64 positions). params 5,310,976 (1.0245× dense), bytes 5.33 M.
- Gates: ppl 0.902× (≤0.97 promote ✓), tps 7674 (≥35 ✓), RSS 15 MB (≤400 ✓),
  sentences ✓, d2 0.917 (≥0.75 ✓), 4-gram run 1 (<6 ✓), NLL log2(2.858)/
  log2(3.168)=0.91× (≤2.5 ✓). Equal-token 0.962 ✓ >3% both views.
- Stop rules met → wave loop ends; final packaging next (best_model/, demo,
  BENCHMARKS.md, final report).

## Wave 7 — corrective retrain of haltwin (WAVE=7)

Bug found while packaging the champion: **MoEBlock never implemented
windowskip** — torch trained/evaluated haltwin WITHOUT the span cap while the
C++ runner applied it (j0=t-63 for common bytes) during benchmarks → the
bench function ≠ the trained function (structural, beyond act-quant). Fix:
MoEBlock now builds the same `dist >= 64` mask as DenseBlock/attend_at
(semantics verified: n=70 parity MATCH with the window active). The shipped
w6 model's numbers stand as measured (ppl is torch-self-consistent, tps/samples
are C++-self-consistent) but the two views described slightly different
functions — wave 7 re-enters haltwin so all three (train/eval/bench) share one
function. Parity note: the w6 model also shows weight-dependent
softmax-amplified act-quant drift (t=0 diff 0.001 → t=2 0.21, top1 flips at
some n) — same accepted class as attroute/commonskip (decisions, buckets and
iters verified identical both sides).

### Wave 7 results (run 49623106168, all green)

| idea | steps | tokens | ppl | ratio | @1.5M | r@1.5M | tps | RSS | sent | d2 | run4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 399 | 1.63M | 3.148 | 1.000 | 3.220 | 1.000 | 3813 | 26 MB | ✗ | .959 | 1 |
| **haltwin (corrected)** | 668 | 2.74M | **2.845** | **0.904** | 3.077 | **0.956** | **9127** | 15 MB | **✓** | .966 | 1 |

**CHAMPION CONFIRMED**: all gates pass (ppl ≤0.97 promote ✓, 9127 tok/s ✓,
RSS 15 MB ✓, sentences ✓, d2 .966 ✓, run4 1 ✓, NLL 0.91× ✓) with train/eval/
bench now sharing one function (n=70 parity MATCH with the window active).
Packaged to best_model/ via collect run 49624664713.
