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

## GPU round 4 (evo-gpu-r4) — results (complete)

All 10 islands populated (the inference-leak fix held on CUDA), 94.3-min
wall, adaptive steps hit the floor (60 — preflight measured T4 tok/s
lower than modeled at batch 48). Global champion (isl1): `gate →
outer_write(λ0.9) → dual outer_read`, 4-slot×64 state, 17,894 params,
gate PASS (max_act 140), rescore 8.37 stable, heldout_acc 0.109,
400-step curve 56 → 2.26. **Fourth independent replication** of the
associative-memory core (round-1 ARM: 2×45; ARM r1: 16×48; ARM r2:
4×48+conv; GPU r4: 4×64 dual-read). Channel note: results push lagged
script end by ~100 min — patience, not failure, is the right response
to a missing results dir.

## Champion head-to-head (identical budget: 110 steps, seeds 4242/777/31337)

| champion | fitness mean ±sd | query acc |
|---|---|---|
| gpu_r4 (17.9k params) | 10.70 ±0.14 | 0.062 |
| arm_r1 isl19 (7.6k) | 11.89 ±0.79 | 0.083 |
| **arm_r2 isl14 (8.8k)** | **10.93 ±0.075** | **0.156** |

Winner: **isl14** (`conv → outer_write(λ0.9) → outer_read → gate`, raw
skip) — best accuracy, tightest variance. Sent to Stage 2.

## Stage 2 — evo-onto-r1 (dispatched 2026-12-25 22:50Z)

Locked isl14 graph → 262-id byte tokenizer → real-code corpus
(requests/flask/pydantic/uvicorn, 48 MB cap, no benchmark text) →
85-min training budget, val in bits/byte, streaming generation sample.
Success criteria: bits/byte well below the 4.7-4.8 untrained-zone,
monotone val curve, coherent-ish generation sample, gate PASS at the
new vocab. (r5's champion push still pending at dispatch time; if it
lands and wins the head-to-head, it becomes the next ontogeny seed.)

## ARM rounds 3-4 (evo-arm-r5 deep warm-start, evo-arm-r6 long-horizon)

- **evo-arm-r5** (20 islands, gens 10, steps 180; islands 0-6
  warm-started with the three champions via `--seed-json`): 20/20
  green, 245 cells. **Warm-start did not beat cold exploration** at
  this scale (best rescore: warm 10.83 vs cold 11.07, isl12 6,548
  params acc 0.156) — champions occupy niches that damp
  diversification. Merge crown: rescore 13.50 (7,574-param
  associative-memory line again). delta_write: 8/245 cells.
- **evo-arm-r6**: all-cold islands at `--task-T 96` (long-horizon,
  double memory interference) — the targeted test of whether
  delta_write's erase-before-write wins when overwrites dominate.
- Ontogeny CPU scale run: 8,000 steps/21.7 min → **2.67 bits/byte**
  (from 3.14 @3k): the evolved 30k-param graph keeps improving as a
  real LM. Calibrates the T4 config for when Colab quota returns.

## Long-horizon round (evo-arm-r6c, T=96) — delta_write verdict

20/20 green at task_T=96 (verified in metrics; two earlier attempts
silently ran T=48 — a workspace snapshot revert dropped the CLI
passthrough; detected by checking metrics.json for the task_T key).
Result: **delta_write still does not win** — 6/232 cells, best delta
cell 4.92 vs ~11 for additive outer_write cells, even at double
interference horizon. The associative-memory attractor (outer_write →
outer_read + skip) is robust across T=32/48/96. Keep delta_write in
the mutation space (no harm; it does bootstrap occasionally) but the
RWKV-7-style edge likely needs per-channel gating + decoupled
removal/replacement keys — flagged as a future primitive upgrade, not
implemented wholesale.

Ops note: this workspace's snapshot restores have twice reverted files
between edit and commit (fitness.py fixes, evolve.py task_T
passthrough). Discipline: always verify the patched file's behavior
(functional check, not just syntax) before dispatching any run.

## Channel status (as of 2026-12-26 06:43Z)

Colab T4 channel down since ~19:12Z Dec 25 (r5, ontogeny dispatch, and
the evo-gpu-test2 probe produced nothing; healthy latency was ≤100
min). Consistent with free-quota exhaustion (~day reset per user).
**A fresh job.json edit will be required when quota returns** — the
old dispatch triggers were dropped, not queued. Ontogeny config is
ready (isl14 champion, 48 MB real-code corpus, 85-min budget); local
CPU scaling run reached 2.67 bits/byte and calibrates expectations.

## ZeroGPU channel first contact (2026-12-26 10:11Z dispatch, 10:19Z result)

- **Turnaround: 8 minutes** (vs Colab's ~100-min result lag). device=cuda
  confirmed; the space echoes job config (run_id, script) in
  results/<run_id>/zerogpu_result.json.
- **Contract mismatch:** ontogeny.py's stdout/artifacts did NOT come
  back (no [ontogeny] lines; only the space's own
  {"device","loss":0.042,"config"} — a value nothing in our code
  produces). The gpuss space appears to run its own GPU self-test
  rather than the submitted script. Today's ~5-10 min budget assumed
  consumed; no re-fire today.
- Next attempt (tomorrow): adapt a minimal burst script to the
  observed contract — print a single final JSON line and write
  artifacts to every plausible output location (/content/output,
  ./output, $OUTPUT_DIR) — then verify propagation before spending
  the budget on a real ontogeny burst.

## Champion pool validation (2026-12-26, cross-seed-set discipline)

6 fresh seeds per judge, both optimizers, 110 steps:

| candidate | muon | adamw | acc (m/a) | verdict |
|---|---|---|---|---|
| isl12_r9 (pool 15.17) | 15.09±2.35 | 10.62±4.93 | .115/.135 | pool number fragile |
| **isl7_r7 (pool 12.48)** | **12.68±0.61** | **12.17±1.32** | **.177/.161** | **true champion — robust + smallest (5.6k params)** |
| isl14_r2 | 10.45±2.50 | 10.29±1.90 | .234/.182 | best accuracy line |
| isl7_r12 (pool 16.80) | 10.61±7.52 | 3.58±4.88 | .146/.167 | fragile, rejected |

Lessons: (1) pool rescore numbers need a fresh-seed-set validation step
before crowning; (2) merge crowns sometimes beat island metrics at
predicting robustness; (3) **designated ontogeny-burst genome:
isl7_r7** (on main at results/evo-arm-r7/champion_isl7_r7.json).

## Automation layer (2026-12-26 — eliminating session-start waste)

- **tools/bootstrap.py**: one command reconciles everything the
  workspace snapshot breaks — git (fast-forward if behind; REBASE if
  local commits diverged, after the aggressive reset once lost a
  commit), pip packages, untracked artifact recovery (auto-commit+push),
  live GPU job status via results/<run_id>/status.json, zerogpu/colab
  budget state.
- **tools/watch_arm.py**: background round watcher (polls gh, downloads
  island/merge artifacts directly, and writes
  evo_runs/<tag>/WATCH_SUMMARY.md). It never hard-resets a dirty tree;
  missing files are copied without clobbering local work.
- **tools/watch_gpu.py**: background monitor for the GPU dispatcher's
  `results/<run_id>/status.json` and `live.log`; saves final console.log
  under `/tmp/gpu-watch-<run_id>/` when published.
- **tools/cross_validate.py**: reproducible fresh-seed, two-optimizer
  champion check with per-seed values and a JSON summary.
- Recovery commands: `python3 tools/bootstrap.py`, then
  `python3 tools/watch_arm.py <run_id> <tag>` or
  `python3 tools/watch_gpu.py <run_id>` as background processes.
- **CPU-side prep so GPU minutes go straight to gradient updates**:
  pre-built corpus cache on main (results/corpus_cache/
  code_corpus_v1.txt.gz, 10.9 MB pure-python text; ontogeny
  --corpus-url skips all in-run fetching; byte-level = zero
  tokenization), curriculum warmup (--warmup-short), READY payloads:
  docs/NEXT_COLAB_JOB.json (evo-onto-c1) and docs/NEXT_ZEROGPU_JOB.json
  (probe-then-burst).
- **Merge cross-validation**: crowned champions now get a fresh-seed-set
  check (mean + worst-case) — isl7_r12-style fragility (fits
  [0.13, 13.4, 14.4, 17.9]) is caught automatically; isl7_r7 verifies
  ROBUST ([12.5, 12.1, 12.2, 11.5]).
- **Multi-state seeds** (45%): r12's best champion evolved a second
  state buffer; seeds now cover that niche from gen 0.

## Equal-budget ontogeny A/B (2,200 muon steps, 10.9 MB real-code corpus)

| champion genome | val bits/byte |
|---|---|
| **isl7_r7** (cross-validated task-champion) | **2.98** |
| isl12_r9 (pool flash 15.17) | 3.26 |

The cross-validated champion also wins on the LM side — pool
flash-numbers mislead in both fitness AND ontogeny. Artifacts:
evo_runs/onto-local-r3/. (Prior 8k-step isl14 run: 2.67 — scaling
curve intact.)

## r14 cross-validation (2026-12-26, 8 fresh seeds, muon, 110 steps)

- r14 merge crown: mean 12.02, worst 10.48 → **ROBUST** (backup burst
  genome, on main at results/evo-arm-r14/champion_crown.json, 6,662
  params). isl16/isl14 island champions also robust (11.81/11.79).
- The muon-era pool is maturing: robust champions now come from every
  round, not just r7.

## ZeroGPU execution hardening (2026-12-26)

- Public ZeroGPU documentation describes a Gradio/`@spaces.GPU` runtime:
  real CUDA is available inside decorated calls, with a short per-call
  duration window. The existing gpuss result only contains its fixed
  self-test, so arbitrary-script execution remains unproven.
- `evo/zgpu_probe.py` now runs inside `@spaces.GPU(duration=30)` when the
  runtime exists, and reports argv, spaces/Gradio, environment, writable
  markers, and real GPU gradients.
- `evo/zerogpu_runner.py` wraps ontogeny in `@spaces.GPU` (default 180 s)
  and honors the job output directory; local fallback is CPU-safe.
- Fixed a real smoke-test bug in ontogeny: explicit CLI arguments now
  override job.json args instead of being silently overwritten. Also
  added accurate `steps_done` and failed-status/error summaries.
- Verified locally: direct 2-step run and simulated-spaces wrapper both
  completed with `steps_done=2`; probe decorator test returned a complete
  JSON report. No GPU budget was spent.
- Ready payload: `docs/NEXT_ZEROGPU_JOB.json` (probe first; then a 2.5-min
  wrapped burst using isl7_r7 + cached corpus). Do not edit job.json
  until the probe contract is confirmed and code is on main.

## r13 artifact recovery and champion validation (2026-12-26)

The dirty-tree-safe watcher recovered all 20 r13 island artifacts from
GitHub Actions after the merge-push race. Top screening candidates:

- isl11: rescore 17.554, acc 0.156, 16,601 params.
- isl15: rescore 13.725, acc 0.250, 9,254 params.

Fresh-seed cross-validation (6 seeds/optimizer, 110 steps; full values in
`evo_runs/evo-arm-r13/crossval_top.json`):

| candidate | muon mean±std / min | adamw mean±std / min | decision |
|---|---|---|---|
| isl11 | 16.26±4.24 / 10.29 | 12.55±1.78 / 10.70 | robust candidate; ontogeny test running |
| isl15 | 11.27±6.21 / 0.14 | 9.17±4.08 / 0.12 | reject: catastrophic seed under both judges |

The external GSM8K/BBH CPU caches were also validated (1,319 GSM8K test
rows; 27 BBH task JSONs). Only hashes/counts are committed in
`eval/external_cache_manifest.json`; benchmark text stays out of Git and
ontogeny training.

## Warmup curriculum ablation (partial, matched checkpoints)

The isl7_r7 warmup run used the same 10 MB corpus and 2,200-step target,
but hit its 8-minute CPU cap at step 1,912. Matched validation losses:

| step | baseline | warmup |
|---|---|---|
| 400 | 2.4960 | 2.5279 |
| 800 | 2.3240 | 2.3037 |
| 1200 | 2.1865 | 2.1700 |
| 1600 | 2.0753 | 2.1170 |

The benefit is inconsistent (worse at 400 and 1600), so the curriculum is
not adopted. Full partial artifacts and `matched_comparison.json` are in
`evo_runs/onto-local-r4/`; no additional full rerun was spent.

## r15 results and r16 dispatch (2026-12-26)

- r15 finished; the artifact-safe watcher recovered 20/20 islands and
  the merge crown. Screening leaders: isl3 rescore 12.977 / acc 0.281,
  isl10 12.863 / 0.156; merge crown rescore 15.9199 (27,494 params).
- The r15 merge ran before the automatic cross-validation change, so its
  crown and top islands are being checked with `tools/cross_validate.py`
  before any staging decision.
- r16 dispatched with fresh seed base 616161 (20 islands, 20 gens,
  pop 10, 70 steps, muon, T=48). Its background watcher is
  `r16-watcher-artifact-safe-492ad443`; no foreground sleep loop is used.

## GPU live-probe attempts (2026-12-26)

Three seconds-long probes were dispatched through `job.json` on main;
each was committed before the corresponding dispatch edit:

- `gpu-live-probe-001` — ZeroGPU, `evo/zgpu_probe.py`, config commit
  16:30:40Z. No `status.json`, `live.log`, or result directory through
  16:58Z.
- `gpu-live-probe-colab-001` — Colab fallback with the same probe,
  config commit 16:41:19Z. No live/result files through 16:58Z.
- `gpu-live-probe-testgpu-001` — canonical Colab `test_gpu.py` probe to
  rule out script-path issues, config commit 16:48:59Z. No live/result
  files through 16:58Z.

**No GPU server is confirmed available yet.** The background monitors
were stopped after the no-show probes to avoid continuous polling;
GitHub will be checked intermittently for late publication. Do not stage
a real burst until a probe produces a real script report or the live
monitoring contract is observed. CPU work continued meanwhile:
r16's robust merge crown completed a 2200-step ontogeny baseline at
2.921 bits/byte (`evo_runs/onto-local-r6/`); two fresh-seed repeats are
running before any burst designation.

The fresh-seed repeats exactly matched isl7_r7 because the active graphs
are equivalent: r16's `norm` node and isl7's `tanh` node are disconnected;
both active paths are `outer_write -> outer_read -> gelu`. This is recorded
in `evo_runs/onto-seedcheck/effective_graph_check.json`; r16 is therefore
not independent architectural evidence. r17 was dispatched with fresh seed
base 717171 and a five-minute background watcher.
