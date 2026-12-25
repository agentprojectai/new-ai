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
