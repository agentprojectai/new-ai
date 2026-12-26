# Research notes — grounding for engine upgrades

Fetched 2026-12-25 (citations inline). Purpose: every engine change
should trace to published evidence, not taste.

## 1. Fixed-state memory: the delta-rule family (adopted → `delta_write` op)

The 2024–2026 line DeltaNet → Gated DeltaNet (Yang/Kautz/Hatamizadeh,
ICLR 2025) → RWKV-7 "Goose" (arXiv 2503.14456) → Titans (Behrouz et al.)
→ ATLAS (arXiv 2505.23735) converges on one state-update rule:

    S_t = α_t·S_{t-1}(I − β_t·k_t·k_tᵀ) + β_t·v_t·k_tᵀ   (Gated DeltaNet)

Key facts adopted:
- Pure additive outer-product writes (our original `outer_write`) suffer
  **interference**: capacity ≈ number of independent key directions;
  decay alone does not remove stale associations.
- The delta rule erases the state's component along the (normalized)
  current key before writing — one step of online gradient descent on
  the associative recall loss ("test-time training of fast weights").
- RWKV-7: vector-valued (per-channel) decay + write strength; **proven
  to recognize all regular languages** and do state tracking that
  diagonal-transition models cannot — directly our Stage-1 targets
  (vartrack/nestscope).
- Titans: adds a *momentum* (surprise accumulator) and data-dependent
  forgetting on top; ATLAS generalizes the memory to full test-time
  optimization.

**Engine change:** added `delta_write` to the primitive set — slot-state
adaptation of Gated DeltaNet: per-slot gated erase along the normalized
key (`khat = k/‖k‖`), then gated write of the replacement association
through the same key projection `outer_write` uses. O(1) memory, same
cost class (gate PASS at 9.6k tok/s, streams 4k+ tokens with flat RAM).
Verified: grads flow incl. per-slot β; seed-skeleton learnability ≈
outer_write (acc 0.160 vs 0.161) — the primitive is viable, and
evolution can now *discover when erasure beats addition* (e.g. the
overwrite-heavy vartrack task).

Deliberately NOT adopted: chunked WY parallel kernels (our executor is
already sequential-streaming by design; no KV cache is the constraint,
not training throughput).

## 2. Byte-level LMs (Stage-2 ontogeny reference points)

- MambaByte (COLM 2024, arXiv 2401.13660): token-free byte SSM;
  MambaByte-353M trained ~30B bytes → test BPB **0.396 on code**
  (vs Transformer-320M 0.575, MegaByte-758M 0.411). At 8k byte context.
- Byte Latent Transformer (Meta, arXiv 2412.09871): entropy-based
  dynamic byte patching matches Llama-3 at controlled FLOPs; ~50%
  inference savings at patch size 8.

Our ontogeny byte LM is orders of magnitude smaller (evolved graphs,
~50k–1M params), so BPB will be far higher; these numbers serve as
honest external anchors to report against, and **dynamic patching** is
the flagged future idea if per-byte sequential stepping limits
training throughput on T4.

## 3. Procedure notes

- Do not adopt architecture components wholesale — the method is to
  *add primitives to the mutation space* and let selection decide.
  delta_write is an op, not a hardcoded layer.
- Next candidates (evidence pending, do not implement yet): Titans
  momentum buffer as a second state op; per-channel (vector) decay for
  delta_write (RWKV-7 style); entropy/byte-patch mode for ontogeny.

## 4. Muon optimizer (adopted 2026-12-26) — faster iterations, verified

Evidence: Keller Jordan's Muon (SGD-momentum + quintic Newton-Schulz
orthogonalization, coeffs 3.4445/-4.7750/2.0315, 5 steps; embeddings
+ head on AdamW); Moonlight report (arXiv 2502.16982): ~2x compute
efficiency vs AdamW; NanoGPT speedrun 1.35x.

**Local A/B (12 genomes, fixed batches):**
- Muon does NOT just speed training — it changes WHICH genomes look
  good: rank correlation with AdamW's fitness ranking = 0.44 at 110
  steps, ~0 at 60 steps. The optimizer is part of the selection
  landscape (recorded as a finding, not a nuisance).
- Head-to-head mini-evolution (3 islands each, judged at 220 steps x 2
  seeds under BOTH optimizers): Muon-evolved champions judge equal to
  AdamW-evolved (means 3.48 vs 3.71, overlapping) at 55% of the eval
  cost (60 vs 110 steps) -> ~1.8x iteration speedup, no
  optimizer-specific judging bias.

**Adopted**: `evo/muon.py` (Muon + HybridOptimizer), fitness default
`optimizer="muon"` (evolve/gpu_run inherit), ontogeny `--optimizer
muon`. Ontogeny smoke: Muon@400 steps reaches val 3.19 bits/byte on a
0.5 MB corpus — AdamW needed ~3000 steps for 3.14 on 12 MB. Per-step
learning is dramatically higher; long-run ontogeny config for T4
should use muon + lower step counts.

Surrogate-assisted evolution literature (SA-NEAT: 6x fewer evals)
validates our cheap-screen + re-score protocol; the ranking-correlation
A/B is the practical version of that idea — screening at 60-70 muon
steps is now the standard iteration budget.

## 5. Rapid-iteration round results (2026-12-26, Muon era)

- **r7 (muon rapid, T=48, 20 gens/23 min):** best rescore 12.48
  (program record; prev AdamW best 11.07), mean best_acc 0.219 across
  20 islands (prev ~0.15). Champion isl7 (outer_write -> outer_read ->
  2x nonlin, 16x48) beats the previous champion under BOTH judges.
- **r8 (muon rapid, T=96):** delta_write adoption tripled vs
  adamw@T96 (15/281 vs 6/232 cells) — orthogonalized updates finally
  give erasure structures usable gradients at long horizon. Still not
  dominant.
- **loop>1 findings:** 99.5% of 7746 archived nodes have loop=1 under
  the old mixture. The new repeatop task (one token encodes (op,count)
  -> k state transitions) was added to reward internal iteration, but
  a controlled test shows naive loops HURT the seed skeleton
  (baseline 2.30 vs read-x2 1.49 vs tanh-x3 2.01 loss_drop): loops
  must co-evolve with structure (saturation, re-read semantics), they
  are not free fitness. repeatop stays in the mixture; evolution
  decides.
- Process: every engine change is now verified by a functional check
  (metrics key present, task_T recorded) before dispatch — the
  workspace snapshot revert bit twice before this discipline.

## 6. Next state-update candidates (research only; not adopted yet)

Sources: Titans, Behrouz et al. (arXiv:2501.00663,
https://arxiv.org/pdf/2501.00663); RWKV-7 "Goose" (arXiv:2503.14456,
https://arxiv.org/html/2503.14456v2).

- **Titans surprise momentum:** the paper uses an auxiliary buffer
  `S*_t = eta_t S_t + (1-eta_t) S*_{t-1}` and then updates memory with
  that momentum. Our current node model writes one named state per
  node, so a faithful primitive needs an explicit second persistent
  state (or a separate momentum node), not just a new scalar coefficient.
  Hypothesis to test later: a `momentum_write` primitive with a declared
  velocity state, shape/gradient checks, and evolution selection.
- **RWKV-7 vector gating:** the current `delta_write` has a learned
  `lam` with the state shape (per-channel decay) and a per-slot `beta`,
  but beta is not channel-vector-valued and erase/write keys are not
  decoupled. The paper's vector-valued, input-dependent `w_t`/`a_t` and
  separate removal/replacement keys are therefore not yet represented.
  Candidate: a separate `delta_write_vec` primitive so existing
  checkpoints remain compatible; require local shape, finite-loss, and
  gradient tests before adding it to `OPS`.

These are research hypotheses only. No benchmark claim or architecture
adoption is made until the corresponding functional tests and a
fresh-seed evolution comparison pass.
