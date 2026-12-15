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

## Wave 3 (dispatched)
Six slots, 4/6 genuinely novel: dense (ctrl), moe2 (champion carry),
**moe-halt** (A6×A8: hash-gated expert reapplication — dynamic depth inside
the cheap path), **headroute** (A21: per token only heads {2b,2b+1} active
by id hash — same tensors as dense), **deltaattn** (A22: delta-rule linear
attention S_t = S + β(v−Sk)⊗(k/‖k‖²), no softmax/RoPE; L=2 + ffn=2976 →
0.9961 params; scripted scan with detach-every-8 truncated BPTT),
**commonskip** (A9: FFN skipped for the 10 most frequent bytes — fixed
integer-exact gate, ~65% of English byte traffic). Dropped from the earlier
plan: circffn (A7 analytically dead at d=256 — circulant matvec is O(d²)
same as dense with ~d params, fails the ±5% param gate with no speed win),
ssmmoe (deferred: ssm family's slow-step problem first needs the jit-scan
mutation). Param gates measured: 0.9961–1.0245. Local parity: top-1 MATCH
for moe-halt/headroute/deltaattn @n=64; commonskip tracks hidden states
with correct skip semantics @n≤4 and top-1 MATCH at n=16–56, flippy at
n=8/64 from act-quant drift (accepted class, cf. mtp). Local x86 decode vs
dense 1217 tps: commonskip 2714, moe-halt 2336, deltaattn 1359,
headroute 1321.
