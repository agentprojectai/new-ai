# Batch 13 — generation pass targeting the measured beefs (2026-12-23)

Protocol (user directive): generate FIRST, write down, THEN web-search
each for prior art. If it exists → struck, not presented as new.
Batches 1–12 are recorded in `docs/V2_IDEAS.md` / `docs/BATCH12_GENERATION.md`
/ `docs/CROSS_DOMAIN_GENESIS.md`.

## Beef issues addressed (no candidate without a named beef)

- **AN14** — exact-sequence arithmetic wall: prod top-1 byte accuracy
  74.8% ⇒ P(byte-exact 100–300 B body) ~ 1e-13. Greedy decode is
  arithmetically hopeless; capability must come from *search* or from
  raising per-byte skill on body bytes specifically.
- **AN15 / B2** — val NLL ≠ capability: raw val halved (2.406→1.262)
  with zero E6 movement. Yardsticks must be function-body NLL and
  parse/stmt rates, not random-window val.
- **B1** — E6 = 0/164 at every val level; loops, never bodies.
- **AN1** — ctx inversion (@512 worse than @256 at equal budget).

## Candidates and prior-art verdicts (searched 2026-12-23)

| # | Candidate | Beef | Verdict | Prior art |
|---|---|---|---|---|
| L1 | **Body-focused loss**: CE only on indented function-body bytes; signature/docstring/comment bytes = pure context | AN14, B1 | **STRUCK as novelty** (existing mechanism); **kept as engineering lever, untested here** | Selective loss masking (BLOOMZ/mT0 target-only loss); PANGU-CODER CODE-CLM (code-only loss, docstring as context) |
| L2 | **Pass@k + execution-verified selection**: sample k completions, execute official tests, keep a passing one; report pass@k alongside greedy pass@1 | AN14, B1 | **STRUCK as novelty**; **kept as system lever — NEVER MEASURED in our E6** (harness was greedy-only, `temperature=0.0`) | Rejection sampling / STaR / RLVR family |
| L3 | Harmonic coupled positional encoding (X3, batch 12) | AN1 | **STRUCK** | HP-RoPE harmonic frequencies (arXiv 2605.27980); FoPE Fourier-series harmonics (ICML 2025) |
| L4 | Differentiable bracket/indent-depth auxiliary head (no parser) | B1 | **STRUCK as novelty** | AST-depth / bracket-misuse probing tasks (2202.08975); EffiSkel skeleton auxiliary loss (2606.06821); indentation-head mechanistic work |
| L5 | Skeleton-first two-pass generation (structure, then fill) | B1 | **STRUCK** | Structure-conditioned generation; EffiSkel skeleton supervision; skeleton-first agent tooling |
| L6 | Multigrid residual cascade, coarse stream → fine stream (C1) | AN1, B1 | **STRUCK as novelty** | Multi-level V-cycle training (2404.07999); coarse-to-fine attention (2017) |
| L7 | Sibling weight-block crossover, shared-init shards (X7) | B1, B3 | **STRUCK** | Evolver (2406.12208), MeGA (2406.04607) — shared-init weight evolution with crossover + mutation |
| L8 | Resonance-damp / learned repetition-inhibition pathway (X2) | G3 loops | **STRUCK as mechanism** | Copy-suppression heads (2310.04625); CF-HoT learned repetition-risk predictor at decode (2026) |

## Generated but deprioritized (recorded, not re-attempted)

- **L9 function-boundary KV reset** (reset attention cache at `def`
  boundaries): family likely occupied (segmented / chunked attention,
  sliding-window cache resets); no measured beef it uniquely solves
  beyond L1/L2. No test.
- **L10 execution-only self-training flywheel at 25 MB scale**: mechanism
  is STaR/rejection-sampling (occupied); the *system* (tiny byte model +
  verifier flywheel on raw code, CPU-fleet) is retained as the production
  plan, never as a novelty claim.

## Verdict on the batch

**Zero mechanism-level survivors** — the 13th consecutive batch with no
unclaimed mechanism. This corroborates the standing finding
(`docs/V2_IDEAS.md`, batches 1–3): LM mechanism space at this scale is
saturated; every idea generated from the literature-soaked prior
distribution has a close prior.

## What is actually being done instead (the honest research program)

1. **Measure L1 and L2 small-scale** (`scripts/smallscale_exp.py`):
   plain vs body-focused loss on real held-out functions
   (requests/flask, file-level split), yardsticks = body NLL,
   greedy parse/stmt/exact, sample-k parse/stmt/exact-any.
   Gate for fleet adoption: bodyloss body-NLL or stmt% clearly better,
   or sample-k ≫ greedy.
2. **Fleet scale** with the AN16 fix (`--shuffle-files`) on wave-3+4
   breadth (the only lever with a measured federation effect, AN13).
3. **E6 harness gains `--k` sampling** (pass@k reporting) so fleet arms
   are judged on the yardstick AN14 says greedy cannot satisfy.
4. **E7 agentic loop** (execution feedback, up to N turns) remains the
   system-level path for pdf/csv/refactor tasks; proposer still 0/3.

No new architecture is claimed anywhere in this batch. If L1/L2 show
signal at small scale, they enter the fleet matrix as single-factor
arms; if not, they are struck with the numbers attached.
