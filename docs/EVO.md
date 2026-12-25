# Evolution program log

## Round 1 — ARM phylogeny (complete)

20-island ARM battery (run 51757594005, 21/21 green). Global champion:
associative-memory controller — input → `outer_write` (λ=0.9) into
2-slot×45 state → `outer_read` + residual skip → tanh → head.
5,708 params, 9.4k tok/s, O(1) verified (+8.7 MB @16k). Post-run
validation found single-seed fitness noise **1.9–10.4×** across seeds
→ multi-seed re-scoring became mandatory. Explosive-graph exploit
(init loss 2.7e14, rewarded for stabilizing) closed by the stability
gate (max_activation > 1e4 cull) + fitness clipping.

## Round 3 (GPU) — failure analysis (complete)

**evo-gpu-r3 (T4): all organisms culled, cells=0 on 10/10 islands.**
Diagnosis chain (all verified against artifacts, not theory):

1. Pre-r3 local smoke had already exposed two crashers:
   - task generators could emit samples longer than T → truncation cut
     the query label → all-empty-mask batches → grad-free `0.0` loss →
     `backward()` RuntimeError (the "does not require grad" bug).
     Fixed: length-capped generators, `make_batch` regenerates
     overlong/unlabeled samples, grad-connected zero fallback.
   - `GraphModel._apply` shadowed `nn.Module._apply` (`.to()` broke);
     renamed `_apply_node`.
2. The actual GPU run then culled with a NEW signature
   (`cull_log.txt`: `RuntimeError: Inference tensors cannot be saved
   for backward`, 68× per island). Root cause: `profile()` was
   decorated `@torch.inference_mode()`; `_router`'s lazy cache copy
   (`t.to(device)`) executed OUTSIDE its `inference_mode(False)` block
   during the probe, caching an inference tensor that later poisoned
   training's `r @ router` save-for-backward on CUDA.
   Fixes: profiler now `@torch.no_grad()` (same no-autograd guarantee,
   no inference-tensor marking); `_router` builds/moves/caches under
   `no_grad`; eval paths `reset_state(1)` after profiling.
3. Guaranteed-artifacts discipline proved itself: the failed run still
   produced `summary.json` (status=failed + cull_diag) and per-island
   `cull_log.txt` — the diagnosis took minutes, not another 22-minute
   silent burn like r2.
4. Snapshot-restore hazard discovered: working-tree fixes for
   `fitness.py` were lost between edit and commit (branch and main
   carried the pre-fix file). Re-applied and re-verified at the exact
   crashing configuration (seed 4242 × 280 steps).

## ARM round (evo-arm-r3, parallel with GPU) — results (complete)

Run 51811142487: **20/20 islands green**, 223 archive cells, 230
hardware culls, fixed-seed screening + 3-seed champion re-scores.

- The global screen-fitness champion (isl5, screen 16.28) **collapsed
  on fresh seeds** ([0.10, 10.42, 0.11]) — the measured selection-noise
  failure mode, now demonstrated end-to-end. `merge_islands` now takes
  the top-8 screen candidates and crowns by re-score mean.
- The stable champion (isl19): `norm → outer_write(λ=0.9) → outer_read
  → gelu` with raw-input skip, **16-slot × 48 state, 7,574 params,
  rescore 11.17 ± 0.16, query acc 17.4%** — an independent replication
  of round-1's associative-memory controller from 20 fresh islands.
  The family is a genuine attractor of the fitness landscape.

## Engine upgrades driven by 2025–26 literature (complete)

- **`delta_write` primitive** (DeltaNet → Gated DeltaNet ICLR'25 →
  RWKV-7 arXiv 2503.14456 → Titans → ATLAS line): per-slot gated erase
  along the normalized key before writing. O(1), same cost class
  (gate PASS 9.6k tok/s); grads flow incl. per-slot β; seed-skeleton
  learnability ≈ outer_write. Evolution can now discover *when erasure
  beats addition* — RWKV-7's vector-gated delta rule is proven to
  recognize all regular languages (state tracking = our Stage-1
  targets). See docs/RESEARCH_NOTES.md for citations and the byte-LM
  BPB anchors (MambaByte 0.396 BPB on code @353M).

## Round 4 (GPU, evo-gpu-r4) — dispatched 2026-12-25 17:06Z

10 islands × 8 gens, pop 8, adaptive steps (60–280), 100-min budget,
island 0 warm-started with the ARM champion genome. Engine on main
carries all fixes: device-safe router, no_grad profiler, length-capped
generators, regenerating make_batch, grad-connected zero fallback,
round-robin budget use, guaranteed artifacts. Stage-2 ontogeny scaffold
(`evo/ontogeny.py`) is smoke-verified and ready to dispatch once the
r4 champion is validated.

## Next steps

1. evo-gpu-r4 results (~19:00Z): validate champion (gate, rescore
   stability, long-run curve), compare against ARM isl19 champion.
2. Dispatch ontogeny (byte-level, real code corpus) on the winner.
3. Later: Titans-style momentum op, per-channel delta decay,
   entropy/byte-patching for ontogeny throughput (see
   RESEARCH_NOTES.md §2/§3).

### r4 post-mortem (added after dispatch)

**evo-gpu-r4 produced no artifacts: killed by the 120-min VM timeout at
the finish line** (dispatch 17:06:53Z + boot ~8 min + 100-min evolution
+ ~20 min finalists/curve ≈ 121 min). Engine healthy — schedule margin
was not. Fixes: r5 uses `max_minutes: 78`; finalist re-scoring steps
now bounded (`min(steps*2, 360)` re-score, `min(steps*3, 540)`
held-out). Rule: `boot + max_minutes + 30 ≤ 120`.
