# Iteration log (mandate step 4: evolve after every failure)

## I-1 — Loom beam search pruned the correct program
**Symptom.** word_sorting induction returned `words;tail(5);tail(3)` (1/3
demos), never `…;sort(lex);join` although it exists at depth 3.
**Diagnosis.** The beam ranked frontier by MDL cost only, so one-stage junk
crowded out longer partial solutions; coverage is the dominant term of
`L(D|π)`.
**Fix.** Rank beam by (−demo coverage, cost).
**Result.** word_sorting held-out 17/20 → **36/40 (90%)** (log E-2).

## I-2 — Demo degeneracy beat the true program (web_of_lies)
**Symptom.** MDL chose `out_const_if_units('no','Yes','No')` — always "No"
— because the first 3 demonstrations all had target "No". 45% held-out.
**Diagnosis.** Not a bug: with that evidence the constant *is* the MDL
optimum. Evidence poverty, as predicted in THEORY §4.1.
**Fix.** General demo selection: from the first 12 raw items pick k with
maximally diverse outputs (active-learning rule, identical for both
systems); demo-k raised 3→5.
**Result.** decision-list/parity programs become reachable; see E-5 log.

## I-3 — Tokenisation split on punctuation
**Symptom.** `it&t` became `it & t` in word_sorting outputs.
**Fix.** whitespace tokens; `after_token` compares with punctuation
stripped. word_sorting held-out improved further.

## I-4 — Compressor training throughput (physical constraint)
**Symptom.** v1 PPM: 24 MB corpus ≈ 20-30 min in CPython (string-tuple
contexts); claim "streaming MB/s" falsified on this implementation.
**Fix (v2).** interned integer token ids, incremental context tuples,
MDL-preserving `prune()` (drop singleton evidence in deep orders).
**Result.** 2 MB in 40 s under full CPU contention; serialized model after
prune ≈ **1 MB per 2 MB corpus**; deployment size shrinks ~100× vs v1.

## I-5 — CPU contention invalidated timings
**Symptom.** llama.cpp generation fell 8.8 → 0.33 tok/s while WEFT trained
in parallel (2 cores shared); battery timings unusable.
**Fix.** strict serialisation of workloads; per-item wall-clock is only
measured with the machine otherwise idle.
**Result.** protocol note added to EXPERIMENTS.md §4.

## I-6 — Program-length barrier (multistep_arithmetic_two)
**Symptom.** no consistent program found (coverage ≤1/3); outputs garbage
constants. Expected: parenthesised mixed-precedence arithmetic needs a
recursive evaluator whose MDL length exceeds the bounded search depth.
**Status.** predicted (THEORY §4.2), confirmed. Future work: DreamCoder-
style library learning / wake-sleep search guidance.

## I-7 — LLM baseline deep-thinking cost
**Symptom.** MiniCPM5-2B in think mode spent 512 tokens (66 s) *without
answering* a GSM8K probe; direct mode (`enable_thinking=false`) answers in
0.6-2 s but under-sorts and can enter repetition loops.
**Fix.** both configurations are measured (full battery in direct mode;
deep-thinking subset with 1024-token budget); comparison uses the stronger
per task.
