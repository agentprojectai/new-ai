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

## Wave 2 (dispatched)
Six slots: dense (control), moe2 (A8 hash-routed expert banks, L=2 shared
attn + 4 experts), halting (A6 tied-ffn reapplied k=1+((hash32>>16)&1) times
per token), hybrid (A16 conv x4 + attn x2, ffn=992), hybsm (A4+attn
chimera: 5 ssm + 2 attn, ffn=768), kvfree (A30 q-only projection,
K=V=post-LN1 hidden, L=7). New distinct = 5 (10 total across waves; wave-2
novelty 5/6). Param gate measured: 0.9876–1.0394 of control. Dropped from
the earlier plan: ssm v2 (wave-1 ssm scrapped — slow steps, ppl 1.5×;
jit-scan mutation deferred to a later wave), mtp (near-miss +7.8% tps only
with degenerate d2 heads — not a promotion candidate). All 10 archs pass
local torch-vs-C++ top-1 parity (mtp @n≤32, known act-quant compounding
beyond).
