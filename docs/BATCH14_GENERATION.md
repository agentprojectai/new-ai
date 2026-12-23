# Batch 14 — generation pass targeting the semantic wall (2026-12-23)

Protocol: generate FIRST, write down, THEN search. Verdicts below are
from searches run after generation.

## Beef addressed

AN34: syntax is a sampling problem (greedy 0/15 parse → sample@12
12–15/15), but **exact-body match is 0/15 in all four cells** —
semantics, not syntax, is the remaining wall. AN14 (75% top-1 byte
accuracy ⇒ byte-exact bodies arithmetically hopeless under greedy)
and AN15 (val ≠ capability). Candidates must attack the semantic
gap, not re-litigate syntax/presentation (exhausted: AN10/12/15/17/18).

## Candidates

### S1. Syntax-only self-training flywheel
Sample k completions for training-set functions, keep only ones that
*parse* (no tests available for arbitrary corpus functions), SFT the
model on its own parseable samples (loss on the sample bytes only).
Iterate. Question: does syntax-only rejection sampling improve
sample@k exact rate on unseen repos, even with no execution oracle?
- Beef: semantic wall, at tiny scale with no verifier available.
- Novelty prior: STaR / rejection-sampling fine-tuning owns the
  *shape*; the syntax-only (no-test) verifier at byte-model scale is
  the unmeasured empirical question. **Test locally regardless.**

### S2. Idiom retrieval (nearest function bodies as reference)
TF-IDF/BM25 retrieval of nearest training-corpus function bodies,
prepended as reference context. Already built: `scripts/v2_rag_humaneval.py`.
- Verdict: **STRUCK** (RAG/RETRO prior art, already implemented).

### S3. Draft-then-repair: generate draft, then patch given parse error
Two passes: draft body, then a repair pass conditioned on the draft
+ the parse error string. 
- Beef: loops/parse failures (partially solved by sampling, AN34).
- Novelty prior: self-editing / self-repair family (Self-Edit,
  CodeEditor) — expected struck.

### S4. Internal-consistency ranking of self-samples
Rank k self-samples by agreement (medoid / majority vote over
normalized bodies) with no execution. 
- Beef: selection without oracle.
- Novelty prior: self-consistency (Wang 2022) — **STRUCK**.

### S5. Function-length curriculum
Train on short bodies first, lengthen gradually.
- Beef: AN1/optimization. Novelty prior: curriculum learning —
  **STRUCK**.

### S6. Identifier-normalized training with decode-time restoration
During training, replace rare identifiers with canonical placeholders
(depending on a raw-byte count, no parser); at decode, the model
emits placeholders and a learned restoration maps them back.
- Beef: identifiers are 54% of bytes and the worst top-1 class
  (AN19: 68.4%). If identifier prediction is the bottleneck,
  normalizing it could free capacity for structure/semantics.
- Novelty prior: identifier anonymization/normalization in code LM
  training — **search below**.

### S7. Return-statement-first (reverse-structure) generation
Generate the `return ...` line first, then fill the body above it
(structure-first, content-second).
- Beef: semantic wall. Novelty prior: reverse-order / structure-first
  generation — **search below**.

## Searches (run after generation)

- S6: identifier anonymization/normalization for code language models.
- S7: return statement first / reverse generation code completion.
- S3: self-repair draft then patch parse error.

## Verdicts (searched after generation)

| # | Verdict | Prior art |
|---|---|---|
| S1 | Mechanism struck (rejection sampling / STaR); **syntax-only verifier at tiny byte scale is untested** — kept as the next local experiment (flywheel prototype, after exp2) | STaR, rejection-sampling fine-tuning |
| S2 | Struck; already implemented (`v2_rag_humaneval.py`) | RAG / RETRO |
| S3 | Struck | Self-editing / self-repair (Self-Edit, CodeEditor family) |
| S4 | Struck | Self-consistency (Wang 2022) |
| S5 | Struck | Curriculum learning |
| S6 | Struck | OOV anonymization (NAACL 2021): rare identifiers → VAR1… placeholders, exact mechanism incl. frequency threshold |
| S7 | Struck | Reverse language models (Ledom, arXiv 2507.01335); reverse decoding for terminal constraints (Hafez et al.) |

**Batch 14: zero mechanism survivors again.** The pattern is now
unambiguous across 14 batches — the only untested questions left are
*empirical* (does a known mechanism help at 25 MB / CPU scale?),
which is what exp2 (L1 generalization) and the S1 flywheel prototype
will measure. No new architecture is claimed.
