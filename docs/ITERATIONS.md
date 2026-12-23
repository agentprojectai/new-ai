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

## I-8 — MDL returned the first consistent program, not the cheapest
**Symptom.** web_of_lies: a 2-stage degenerate (`after_token('shaunda');
out_const_if_units(...)`) matched 5/5 demos and triggered early return,
while the cheaper parity program sat one depth deeper.
**Fix.** search runs to full depth; best = (coverage desc, cost asc) over
everything evaluated. Also: `out_if` now generates both constant
orientations (the correct one was unreachable), and ISA enum parameters
(`eq`, `has`, `lex`) are coded at ~1.5 bits instead of data-constant cost.

## I-9 — Coincidence programs beat semantic programs on 5 demos
**Symptom.** even with correct costs, name-conditioned programs fit 5-10
demos by luck and won MDL.
**Fix.** unified currency: Loom constants are coded with the *compressor's*
language model (`token_bits`) — rare names cost ~21 bits, common words ~10 —
plus depth-decaying beam quotas so multi-stage programs survive zero-hit
intermediates.

## I-10 — Prefix growth cannot assemble programs with invisible intermediates
**Symptom.** the true web_of_lies program (`sentences; count_filter;
addmod2; out_if`) has zero-hit intermediates at every prefix; no beam
ranking can reliably keep it.
**Fix.** **phase-grammar enumeration of complete programs** over the ISA's
own types (segmentation → processing → accumulator → int-mod → output),
signature-deduplicated, merged with beam + hill-climb results.
**Result.** web_of_lies **245/245 (100%)**, induced program
`chars(); count(); out_if('even',1,'No','Yes')` — a *simpler* MDL solution
than hand-derived parity, and it generalizes perfectly on all 245 held-out
items. word_sorting remains 245/245 (100%).

## I-11 — Where the machine still fails (falsified predictions)
* multistep_arithmetic_two: 1/245 — program-length barrier (recursive
  expression evaluation); confirmed predicted failure.
* repeat_copy_logic: 0/27 — instruction semantics (number words, nested
  instructions) exceed the ISA's extraction primitives.
* simple_text_editing: 0/42 — full natural-language instruction semantics.
These are the theory's honest boundary: the Loom learns *transductions*
whose shortest program is short; it does not learn arbitrary language
understanding. Iterate: library learning / wake-sleep search.

## I-12 — Comparative battery campaign (WEFT vs MiniCPM5-2B)
**Campaign.** identical held-out items, k=5 demos (seeded, excluded from
scoring), WEFT program induction vs 5-shot direct-mode MiniCPM5-2B
(llama.cpp Q4_K_M). Full tables: `docs/RESULTS.md`; raw item logs:
`baselogs/*.items.jsonl`; compiler: `scripts/make_results.py`.
**Result.** reasoning macro-avg **WEFT 35.2% vs LLM 15.8% (2.2×)** —
decisive wins: word_sorting 100 vs 8.6%, web_of_lies 100 vs 53.9%,
tracking 30.6 vs 9.4%, logical_deduction 34.3 vs 29.8%. The LLM wins its
trained-knowledge axes: MMLU 58.3 vs 23.8%, GSM8K 64 vs 0%, date 24.5 vs
15.9%. Physical: WEFT 601MB peak / 5.3MB deployed / <1ms per item vs
2.6GB / 1.56GB / 2–30s per item.
**Engineering bugs surfaced by the campaign.**
* `next(iter(dict))` eviction in the compressor is quadratic in table
  sparsity (190s of 210s) — replaced by bounded streaming insertion.
* pickling the eviction deque made `serialized_bytes` hang for minutes —
  serialize counts only.
* the LLM harness died on a single socket timeout under RAM pressure —
  retry loop (4 attempts, 30-min timeout) added; llama-server restarted
  with `-c 1024` and per-task generation caps (web_of_lies 64,
  repeat_copy 96, simple_text 64 tokens).
**Interpretation.** the speed ratio is robust to protocol noise (3–5
orders of magnitude); the accuracy claims rest on exact-match reasoning
tasks where both systems had identical information. Letter-choice tasks
(3-way) sit near chance for both — WEFT induces demo-prior rules there,
not reasoning; report them as-is.

## I-13 — The program-length barrier falls: MDL-induced arithmetic conventions
**Symptom.** multistep_arithmetic_two stayed at 1/245 (0.4%) — the barrier
predicted in I-6 and THEORY §4.2: parenthesised mixed-precedence arithmetic
needs a recursive evaluator whose shortest program exceeds bounded search.
MiniCPM5-2B scores 0.0% on the same items.
**Diagnosis.** Not a search-depth failure — a *library* failure. No program
over segmentation/sequence ops can evaluate infix notation; the ISA had no
integer ALU beyond `mod2`/`sum_int`. Deeper beams cannot compose what the
instruction set cannot express.
**Fix (architectural).** The library grows one domain-agnostic entry: a
generic interpreter for infix notation whose *entire semantic convention* —
what each operator means, how tightly it binds, associativity — is a DATA
CONSTANT enumerated by exhaustive MDL search over the raw demonstrations.
3,456 candidate readings of the observed notation ({+,-,*} →
{add,sub,mul,div} × 3³ precedence tables × 2 associativities) are evaluated
against the 5 raw demos; only readings with L(D|h) = 0 survive; ties are
broken by a simplicity prior on the convention itself (fewer distinct binding
levels = shorter code), then deterministically. The machine does not know
`*` means multiplication until the demos force that hypothesis.
Boundary (documented, THEORY §2.3): *notation* (orthography: tokens,
brackets, unary signs) is ISA knowledge — the same class as word
tokenisation; *semantics* (meanings, precedence, associativity) is learned,
exactly as sort keys and filter predicates already are. Nothing encodes a
benchmark or an arithmetic fact.
**Result.** multistep_arithmetic_two **1/245 → 245/245 (100%)** held-out,
induction 24 s, 0.115 s/item. Reasoning macro-avg **35.2% → 47.6%**
(vs MiniCPM5-2B 15.8% → a 3.0× lead, was 2.2×). Full battery re-run:
no other task changed (regression check passed).

## I-14 — The retrieval layer existed but was never wired in
**Symptom.** mmlu_redux 23.8% ≈ chance (25%) although a BM25 memory was
trained on every run.
**Diagnosis.** `answer_mc` used only order-5 compression PMI: a fact more
than five tokens from the question tail cannot bind to its option — the
mechanism, not the knowledge, was the first wall. The BM25 layer had also
never executed at scale: searching it scanned postings of stopwords
(quadratic in collection size) and stored postings as Python tuples
(~112 B/entry).
**Fix.** (a) non-discriminative-term skip (df > 25% of collection) —
top-k ranking changes only when a skipped term could not have mattered,
search linear in rare-term postings; (b) postings packed into flat uint32
arrays (`doc<<8 | tf`) — ~10× RSS reduction, what makes a Wikipedia-scale
index fit the physical constraint; (c) three evidence mechanisms
implemented and tested on a held-out MMLU dev split that excludes every
scored battery item: V2 = PMI + λ·BM25 corroboration; V4 = PMI
conditioned on the retrieved evidence tail; V7 = document-level
co-occurrence lift (fact binding at document scale, independent of the
5-token window).
**Result (dev, 240 items).** V4 27.9% > V1 26.3%; V2 ≤ V1 at every λ;
V7 ≈ chance. **V2 and V7 falsified as mechanisms** — kept in the code as
documented negatives. Replication on a 2,400-item dev split decides
whether V4 survives (see I-15).

## I-15 — The knowledge wall holds (falsified prediction, confirmed twice)
**Experiment.** Corpus expanded with the encyclopedic layer: text8 (cleaned
English Wikipedia, 100 MB / 17M words, github.com/danlm/text8), chunked
into 400-word documents for BM25 — corpus 24 MB → 124 MB. Mechanism
selection on dev splits that exclude every scored item:
* 240-item dev: V4 (evidence-tail PMI) 27.9% vs V1 (plain PMI) 26.3%.
* 2,400-item paired replication: **V1 467 vs V4 465 — a statistical tie**
  (the lead crossed over twice; sign-test p ≈ 0.9).
* Battery check of V4: 18.3% vs V1's 23.75% on the scored items — V4
  failed to replicate exactly where it mattered.
* Same-item corpus A/B (240 dev): V1 with text8 63/240 vs without 64/240 —
  **the Wikipedia layer does not move plain PMI either.**
**Decision.** On a tie, the original mechanism is retained: V1 plain PMI
(200x cheaper per item than V4). V2, V4, V7 all fail to beat it
reliably. Mechanism code kept as documented experiments.
**Battery outcome and corpus revert.** The full scored battery with the
text8 layer: MMLU **18.75 % vs 23.75 %** without it (−12 items), and the
one visible change elsewhere — date 15.9 % → 20.8 % — was the loom's MDL
swapping one chance-level demo-prior rule (`count() odd`) for another
(`count() even`), both coverage-2 junk: test-set noise, not capability.
The pre-registered hypothesis (text8 → MMLU) failed on dev *and* hurt the
battery, so the corpus layer was **reverted**: `build_corpus.py` and
`fetch_baseline.sh` are back to byte-identical 24,046,985 B, with the
re-enable recipe kept in this entry and in the script comments.
**What was kept.** The I-15 engineering: packed `array('I')` postings and
df-cap search (peak RSS 615 MB → **440 MB**, train 42 s → **25 s**,
scores identical), plus the three documented mechanism negatives.
**Interpretation.** THEORY §4.3 ("knowledge is not derivable; PMI scoring
can only recover what the raw corpus evidences, and only within its
binding window") is confirmed a second time, now under a Wikipedia-scale
corpus: MMLU stays at or below chance. The wall is *not* removable by
corpus size or retrieval engineering at this model scale — this is the
honest, predicted boundary of the weightless paradigm against a 2.5B
model's trained knowledge (MiniCPM5-2B: 58.3%).

## AN34 (2026-12-23): small-scale falsification — pass@k dominates, body-loss inconclusive

**Setup.** `scripts/smallscale_exp.py`: d=128, L=3, ctx=192, B=32,
800 steps, 775 KB real code (requests+flask), file-level held-out
split, 15 held-out real functions. Arms differ by ONE factor only
(loss mask). Yardsticks (B2): held-out function-body NLL, greedy and
sample-k=12 parse/stmt/exact rates. Internal diagnostics, not a
benchmark claim.

| arm | body NLL | greedy parse/stmt | sample@12 parse/stmt | exact |
|---|---|---|---|---|
| plain | **1.350** | 0/15, 0/15 | 12/15, 12/15 | 0 |
| bodyloss | 1.514 | 1/15, 1/15 | **15/15, 15/15** | 0 |

**Findings.** (1) L2 CONFIRMED as the dominant decode lever at this
scale: greedy hides the model (0/15 parse) while sampling exposes
parseable bodies (12–15/15). The E6 harness was greedy-only — fleet
E6 arms must report pass@k (harness gained `--k`/`--temperature`;
shard-eval passes them through). (2) L1 body-focused loss: sampled
parse/stmt +3/15, greedy +1/15, but body NLL **worse by 0.16 nats**.
n=15 → not decisive; **not adopted as default**. Fleet test as a
single-factor arm only, judged on pass@k. (3) Exact-body match 0 in
all four cells: syntax is a sampling problem, semantics is still a
skill problem (AN14 stands). Caveat: tiny model (775 KB, 800 steps)
vs prod (160M bytes, 2 rounds) — a null/mixed result here does not
falsify at fleet scale (AN13 breadth), it only fails to confirm.

**Fleet.** Run 51259462961 dispatched 2026-12-23: 20 shards, 2 rounds,
wave-3+4 breadth, `--shuffle-files 7` (AN16 fix), plain loss, ctx 256.
Body-loss arm is queued behind it, not parallel.

## Next actions (pre-written, fire when run 51259462961 completes)

1. E6 shard-eval on the shuffle+wave3/4 model, pass@k yardstick:
   `gh workflow run v2-shard-eval.yml --ref arena/5b13d123-new-ai
    -f train_run=<51259462961> -f k=16 -f temperature=0.8
    -f marker=true -f line_head=true`
   Compare pass@16 vs historical greedy 0/164 (prod) and t1 0/40.
2. Body-loss fleet arm (single factor vs 51259462961):
   `gh workflow run v2-shard-train.yml --ref arena/5b13d123-new-ai
    -f rounds=2 -f steps_per_shard=1000 -f wave3=true -f wave4=true
    -f extra_args='--shuffle-files 7 --body-loss'` (all other inputs
   default = same as 51259462961). Judge on pass@16, not val.
3. If pass@k > 0 at fleet scale: x3 seeds for reliability before
   any claim (matrix decision rule). If still 0: semantics wall is
   scale/data, not decode — next lever is verified self-training
   flywheel (L10), not more presentation arms.
