# Wave-1 structured tests — gaps, hypotheses, decision rules

Framework: spot gap → hypothesis → experiment → prototype → measure →
scale → transfer. Small batches run on the sandbox while the 20-VM
Actions fleet trains in parallel. Winners scale; losers are discarded
with reasons.

## 1. Measured gaps / anomalies (all from real runs, not guesses)

| # | anomaly | evidence |
|---|---|---|
| G1 | **E6 = 0/164** on both architectures | `docs/RESULTS_V2_E6_proposer_*.jsonl` |
| G2 | **every prompt truncated** (tail-keep hid the def signature in 133/164 tasks; model invented wrong names) | diagnosis pass over jsonls, 2026-12-21 |
| G3 | completions contain `def` in 111/164 but **0 parseable** — repetition collapse (`_comptextextext…`) | same pass |
| G4 | **conv model emits binary noise** (0/164 parseable) — joint 4-byte head cannot condition on its own group bytes | `RESULTS_V2_E6_proposer_conv.jsonl` sample |
| G5 | **@512 costs almost nothing**: ~1,130 vs ~1,310 tok/s at equal bytes/step — attention is not the bottleneck at this scale | t1 training logs |
| G6 | **E7 pdf = API ignorance**: corpus has zero pypdf/reportlab; MiniCPM itself hallucinated `pypdf.constants.PageLayout` | E7 transcripts; corpus scan |
| G7 | byte LM **cannot follow instructions** (no instruction data in corpus); the instruction line also broke body indentation in executed code | E6 protocol review |

## 2. Testable hypotheses (pre-registered decision rules)

| # | hypothesis | experiment (equal 4.1 MB bytes, common val slice) | decision rule |
|---|---|---|---|
| H1 | longer context wins E6: prompt-fit 19 % → 72 % → 96 % at ctx 256/512/1024 outweighs any per-byte cost | **T1** plain@256 vs @512 (running); @1024 added only if signal is strong | adopt smallest ctx with val NLL ≤ best + 0.05 AND prompt-fit covering ≥ 90 % of tasks |
| H2 | train/eval format alignment: windows starting at `def/class` beat uniform-random windows | **T2** `--anchor-def` @512 vs T1-c512 (orchestrator) | adopt if val ≤ c512 + 0.05 AND E6-limit40 passes ≥ random arm |
| H3 | A1.1 `convar` (micro-AR group head) fixes G4: decode quality ≈ plain, speed ≥ 1.5×, long ctx free | **T3** convar@1024 B2, equal bytes (orchestrator) | adopt for the big model if val ≤ c512 + 0.15 AND decode tok/s ≥ 1.5× plain |
| H4 | corpus composition: pypdf + reportlab + TheAlgorithms lifts E6/E7 | wave-2 after merge (`scripts/fetch_e7_corpus.sh`, 52 MB staged) | adopt if E6-limit40 or E7 solved-count beats the wave-1 winner |
| H5 | byte-native E7 format (comment block → `# solution:` continuation, feedback as comments) unlocks multi-turn repair | E7 `--byte-format` on wave-2 winner vs old format (0/3) | adopt if solved ≥ 1/3 (MiniCPM = 1/3 @1200 tok primary) |
| H6 | retrieval covers API gaps regardless of training data | E6R/E7R `--rag` on winner | adopt if lift ≥ +1 task solved |

## 3. Prototype status

- T1: t1_c256 trained; t1_c512 finishing; val under way
- T2/T3: chained by `scripts/wave1_orchestrator.sh` (background,
  `work/orch.log`, final table `work/wave1_final_val.txt`); T2 relaunch
  guarded against the OOM that killed its first start
- H4: corpus staged in `work/deps/codecorpus_extra` (52 MB) — merged
  only after wave-1 val so the common val slice stays comparable
- H5: implemented (`--byte-format`), pending trained models
- H6: harnesses ready (`--rag` on both evals)

## 4. Scale path for winners (the 20-VM lever)

Winners retrain at scale on Actions (`V2 shard training`: 20 ARM64
shards × federated rounds, `work/` artifacts), with the merged wave-2
corpus. Full-protocol gates: E6 (164 tasks) + E7 (3 tasks). Fixed
MiniCPM5-2B baselines: E6 127/164 = 77.4 %, E7 1/3 @1200 tok
(primary), 2/3 @700 tok. Post-victory bar: MiniCPM5-15B-A2.5B with
its dedicated minicpm5 tool-call parser.

## AN7 (2026-12-22): E6 does not track val NLL at this scale
- Full 20-VM rerun on the PRODUCTION checkpoint (val **1.262** vs t1's
  2.406): **E6 full = 0/164**, completion pathology unchanged — docstring
  example looping ("prime_length = True" x N), prose loops, occasional
  self-recursive `def __init__`; mean completion hits the 512-B budget.
- Local E6-40 protocol runs: prod **0/40 (184 s)**; t1_c256 mid-run 0/15.
- CONCLUSION: halving val NLL (more data) moved E6 by 0. Val NLL on a
  random next-byte slice is NOT the binding constraint for HumanEval at
  10.8M params. Binding-constraint candidates now isolated by the matrix:
  prompt fit (19% @256 vs 72% @512 vs 96% @1024 — E6-40 t1_c256 vs
  t1_c512 running), capacity (t4 d512 relaunched after heads fix),
  optimization (t7 2x steps), anchor windows (t6 queued), seg credit
  (t5 queued), data volume (wave-3 GH run queued).
- Qualitative read of shard completions: model treats the truncated
  docstring as the thing to CONTINUE (it learned corpus statistics
  faithfully); no signal in the head-kept prompt marks "body starts here".
  Byte-format harness (E7) marks it with `# solution:` — E6 has no such
  marker by protocol (prompt must be preserved for test extraction).

## AN8 (2026-12-22): benchmark-contamination asymmetry (measurement note)
- MiniCPM5-2B's 77.4% on HumanEval is a pretraining-era benchmark; its
  training set almost certainly contains HumanEval (or its solutions).
  Our pipeline excludes HumanEval from the corpus BY DESIGN (anti-
  contamination constraint) and the model has never seen a HumanEval
  prompt. The 127/164 vs 0/164 gap therefore mixes capability with a
  contamination differential we refuse to exploit.
- Action: if a fair comparison point is needed, evaluate BOTH sides on a
  post-cutoff benchmark (e.g. LiveCodeBench) in the same harness; keep
  HumanEval as the stated bar (user directive) but record the asymmetry.

## AN9 (2026-12-22): corpus-growth lever NEVER engaged — merge was a no-op
- `fetch_e7_corpus.sh` / `fetch_code_corpus_w3.sh` both `cd`'d into
  `$OUT` and then ran `cp -r "$OUT"/* ../codecorpus/ || true` — the
  relative glob matched nothing from inside `$OUT`, and `|| true`
  swallowed the error while the success `echo` printed regardless.
- Verified: `work/deps/codecorpus/` contains ONLY wave-1 repos
  (cpython/django/flask/requests). pypdf/reportlab/numpy/... exist only
  in the un-merged `codecorpus_extra{,3}` dirs (52 MB + 1.4 GB).
- **Reinterpretation**: prod val 1.262 vs t1 2.406 was a pure
  TRAINING-SCALE lever (more federated steps over the same 65 MB), not
  data diversity. Every wave-2/wave-3 training to date saw wave-1 only.
  E7's missing API knowledge is explained: the model never saw pypdf/
  reportlab source despite the wave-2 story.
- Fixed (absolute paths + `<repo>-<branch>` idempotency check); pushed
  before wave-3 run start so its checkout gets the fix. Local merge is
  chained to AFTER the an1 arms finish (val comparability), then t1/prod
  re-baselined on the new val slice in the same chain.

## AN10 (2026-12-22): prompt-fit does NOT move E6 (task-level H1 falsified)
- Equal-budget pair, same seed/data/steps, only ctx differs:
  t1_c256 (fit 19%) = **0/40**, t1_c512 (fit 72%) = **0/40**.
- The val-level H1 (ctx inversion) and its task-level corollary are
  both now measured: giving the model 3.8x more of the prompt changed
  zero outcomes. The docstring-loop pathology is not a truncation
  artifact — it persists with the full docstring visible (fit@512 72%).
- Remaining live matrix arms: capacity (t4 d512, OOM-killed once,
  auto-relaunch armed), optimization (t7 2x steps, val 2.48->2.34 by
  step 650), anchor windows (t6 queued), seg credit (t5 queued),
  data diversity (wave-3 GH + t9 sandbox, both behind the corpus fix),
  boundary marker (E6 --marker on prod, running).

## AN11 (2026-12-22): capacity headroom inside the 400 MB budget
- Deployment budget is <=400 MB in PocketPal (q4/q8). Current model:
  10.8M params = 43 MB fp32 / ~21 MB int8. The budget therefore allows
  roughly **100M params at int8 (~100 MB) or ~500M at q4** — a 10-50x
  capacity climb is LEGAL under the constraint.
- Implication for E6: if the t4 (21M) / wave-3 (21x data) arms stay at
  0/164, the next most-beneficial lever is scale, not mechanism — and
  the 20-VM fleet exists precisely to train it. Sketch: 50M d=768 L=12
  (~2h/2000 steps per shard at fleet parallelism), int8 export ~50 MB.
- Decision gate: launch the50M arm only if (a) t4 > 0/40 or (b)
  wave-3 data arm > t1 baseline — otherwise capacity/data are dead and
  the bottleneck is structural (see marker/anchor results).

## AN12 (2026-12-22): boundary-marker presentation lever struck
- E6-40 on prod with the prompt forced to end on a `# solution:`
  comment boundary: **0/40** (vs 0/40 without). def-emission 1/40,
  repetition 3/40 — no qualitative shift either.
- E6 scorecard after presentation/ctx levers: prod 0/164 (full),
  prod 0/40, prod+marker 0/40, t1_c256 0/40, t1_c512 0/40.
  Levers killed so far: prompt fit (AN10), boundary marker (AN12),
  raw val NLL via data-scale steps (AN7). Live: capacity t4, steps t7,
  anchor t6, seg t5, corpus diversity wave-3/t9, seeds (untested).

## AN13 (2026-12-22): federation's lever = data BREADTH, not step count
- t7 (single slice, 4.95M chars): train loss keeps dropping
  (1.335 @1800) while val oscillates 1.75-2.07 — classic single-slice
  overfitting. t4 (same slice, wider): val 1.878 @600, converging
  faster than t7 on the SAME data.
- prod (val 1.262) was trained as 20 shards x disjoint files x 2 rounds
  => ~80-160M DISTINCT bytes. t7 sees 4.95M bytes on repeat. The
  federation win is breadth of data at fixed model, which also explains
  why more steps alone (t7) cannot reach prod val.
- Corollary for t9: chars=5M but drawn round-robin from the 1.4GB pool
  (thousands of repos vs t1's 4) — same byte budget, ~500x repo
  diversity = the clean data-diversity isolation.

## AN14 (2026-12-22): the E6 wall has an arithmetic face
- **prod top-1 byte accuracy on the val slice = 74.84%** (top-3 86.75%,
  nll 0.925 on the w1+w2 slice; prod re-val on that slice = 0.963).
- Under a naive independence model, P(argmax-perfect run) =
  5e-7 (50 B), 2.6e-13 (100 B), 6.8e-26 (200 B). A HumanEval body is
  100-300 bytes — byte-exact generation is arithmetically out of reach
  at 75% top-1, and only semantically-coherent draws can pass anyway.
- Measured consequence on the real E6 outputs: of 164 completions, only
  **9 (5.5%) parse as Python**; 14 emit a def-name; 8 are repetition
  loops. The capability chain breaks at program-level coherence, not at
  the tests.
- Targets for the matrix arms: raise (a) top-1 byte acc, (b) %parseable
  completions (internal diagnostic, not an external claim), (c) loop
  rate. Corpus content check: 3,519 defs / 4.95 MB, 90% have docstrings
  — training data HAS the docstring→body pattern; the gap is learning
  to land inside it.

## AN15 (2026-12-22): line-aligned prompt head moves the capability chain
- E6-40 presentation matrix on prod (all 0/40 pass@1, so we look at the
  internal chain): baseline head-keep `[:256]` = **5.5% parseable**
  (9/164, def-name 8.5%, close-docstring-in-40B 3.0%).
- `--line-head` (cut head at last newline, never end mid-line):
  **parse 17.5% (7/40), def-name 35% (14/40), closes the prompt's
  docstring within 40 bytes 37.5% (15/40 vs 5/164 baseline)** — the
  model finishes the docstring and reaches the body instead of
  continuing a partial line. Loop rate 10% (baseline 4.9%).
- Conclusion: presentation was NOT exhausted (AN12 only cleared the
  marker and ctx levers); line alignment is a real lever. What remains
  is the semantic layer (AN14: top-1 74.8% byte skill) — presentation
  gets the model to the body, skill must get the body right.
- Arm: `--marker --line-head` combo running (marker alone was dead).

## AN16 (2026-12-22): the single-shard data pipeline was prefix-biased
- `load_code` sorted all paths and packed the FIRST n bytes: the first
  5 MB = **2 of 7 top-level entries** (Python-master + cpython-main),
  1,666/7,621 files (21.9%). Every sandbox matrix arm (t1w2/t6/t7/
  t5/t8/t4) therefore trains mostly on two repos' worth of depth —
  while GH's 20-way round-robin shards span the whole corpus (part of
  why prod's E6 >> any single-shard arm's).
- Fix: `--shuffle-files SEED` (seeded permutation before packing,
  pack key includes the seed). Shuffled 5M spans all 7 top-level
  entries. val becomes the shuffled stream's tail → compare arms via
  E6/parse (common yardsticks), not val NLL (val-slice shift: this
  slice scores 0.963 vs wave-1's 1.262 for the same checkpoint).
- t9 = same 5M/2000-step budget, `--shuffle-files 7`: isolates breadth
  vs depth at fixed bytes (AN13). Queued as chain I after E+F.

## AN17/AN18 (2026-12-22): presentation matrix, statement-level truth
Presentation variants on prod, E6-40 each (all pass@1 = 0):
| variant | parse | **stmt-in-target** | def | loop |
|---|---|---|---|---|
| baseline head-keep (164) | 5% | **1%** | 14 | 8 |
| `--line-head` | 18% | **2%** | 14 | 4 |
| `--marker --line-head` | 90% | **5%** | 1 | 3 |
| `--doc-close` | (running) | | | |
- The marker's 90% parse is a **metric artifact**: after `# solution:`
  the model writes comment/prose lines (`# Separate the string the
  string...`), and comments parse. Statement-level (real code inside
  the target function) is the honest number: **1% -> 5%** (5x, still
  ~0 passes). Marker alone (mid-line head) was already dead (AN12).
- `--doc-close` (close the cut docstring + indent so generation starts
  at the body) running; prod anchored-val NLL = 0.961 vs random 0.963
  — def positions are NOT a weak spot on val; the failure is body
  SEMANTICS (AN14), not def continuation.
- Verdict so far: presentation yields up to 5x on statement-level but
  the semantic layer needs the skill matrix (A-I chains + wave-3).
- `--doc-close` FINAL: parse 10%, **stmt 0/40** — STRUCK (worse than
  line-head; the artificial close + dropped docstring middle confuses
  more than it helps). Best presentation remains `--marker --line-head`
  at stmt 5%; presentation line now exhausted to date (marker, ctx,
  line-head, doc-close).

## AN19/AN20 (2026-12-22): byte-class skill map + class-balanced loss
- **prod top-1 by lexical class** (val, 100 windows): whitespace 94.5%,
  keyword 79.5%, other/identifier 68.4%, comment 57.8%, string 54.7%
  (all 74.8%). The "comment-predictor" hypothesis is REJECTED —
  prose is the model's WORST class; the bulk of bytes (identifiers,
  54% of the sample) sit at 68% and drag the aggregate.
- Loss share follows the same map: unpredictable prose dominates the
  gradient while structural bytes decide program validity.
  **AN20: `--cw` class-balanced loss** (CW_WEIGHTS = other 1.2,
  ws 1.0, comment 0.3, string 0.3, keyword 1.5), per-batch
  `classify_bytes` scanner; mechanism verified (weighted/unweighted
  loss ratio exactly 2.000 at w=2).
- Controlled pair (chain J, B4/800 steps/seed0, sequential to spare
  the box): t10c control vs t10w `--cw` — verdict by byte-class top-1
  (structure classes must rise) + E6 stmt% when available.
- C23 resonance probe on 31 pts (t1w2): dominant "period" 775 steps ≈
  half-record drift artifact (n=31); t6 (23 pts) has no dominant
  period. Needs t7's 4000-step trajectory (80 pts) to discriminate
  epoch-locked oscillation from trend.

## AN21 (2026-12-22): stale-gate incident (chain E)
- Chain E gated on `grep C_DONE work/chainC.log`, but chainC.log still
  held C_DONE from the pre-death era (its truncation only happens when
  chain C STARTS, which itself waits for A) → E fired immediately, ran
  t5 alongside A+D+J, was OOM-killed twice (exit 137), and wrote a
  dead E_DONE that G/I now read as satisfied.
- Re-armed E with a **file-existence gate** (`work/t7_c512_4k.pt`),
  which is stale-proof by construction. Lesson for future chains: gate
  on OUTPUT FILES, not on log markers, unless the log is guaranteed
  truncated-at-start by the producing chain itself.

## Matrix decision rules (2026-12-22, arms A-J + wave-3/4)
Common yardsticks: E6-40 stmt% (statement-in-target, the honest
capability chain), parse%, top-1 byte acc by class (byte_class_acc),
E6 pass@1. Compare arms on the SAME metrics; val NLL only within the
same val slice (val-slice shift + AN16 shuffled-slice caveat).

| signal | decision |
|---|---|
| wave-3 aggregate E6 > prod 0/164 & stmt > 1% | breadth works → wave-4 training era (dispatched 50999719399); keep waves growing toward 1-2 GB |
| t9-shuffle stmt% > t1w2 stmt% | AN16 matters → `--shuffle-files` becomes default for all future arms |
| t6-anchor or t8-combo stmt% > t1w2 | windowing/credit helps → combine winner with shuffle (+cw if adopted); t8>t6 isolates the credit cut |
| t10w structure-class top-1 > t10c (ws/kw/id up, prose not collapsed) | adopt `--cw` as default loss |
| t4-d512 materially > t1w2 | capacity binding → plan ~50M arm on wave-4 corpus (GH, 20 shards) |
| t7-4k (ctx512) > t1w2 at matched steps | steps/ctx binding → longer runs in wave-4 era |
| any arm E6 pass@1 > 0 | re-run that config ×3 seeds for reliability before claiming |
| all arms stmt% ≤ 5% | presentation exhausted; the binding constraint is data volume/skill — prioritize wave-4+ scale-up over more mechanism arms |

Rule: at most ONE new mechanism factor per arm; combine only after
single factors show signal (avoid confounded arms).

## AN20 FINAL (2026-12-22): class-balanced loss STRUCK
Controlled pair (B4/800 steps/seed0/same data), byte-class top-1:

| class | control | `--cw` |
|---|---|---|
| other/id | 0.159 | 0.150 ↓ |
| whitespace | 0.877 | 0.873 ↓ |
| comment | 0.235 | 0.219 ↓ |
| string | 0.216 | 0.195 ↓ |
| keyword | 0.203 | 0.191 ↓ |
| ALL | **0.371** | **0.358** ↓ |

Every class got worse — downweighting prose removed gradient mass
without any observed reallocation to structure at this scale. **Discard
`--cw`** (keep the flag for a possible large-data revisit, but do not
arm it). Mechanism verified working (ratio 2.000), so the strike is on
benefit, not on a bug.

Baseline row for the matrix (t1w2 E6-40): pass 0, parse 8%,
**stmt 0/40**, def 0, **loop 17/40 (43%)** — fresh single-round runs
loop 9× more than prod (5%); loop-rate is a key arm-comparison metric.

## AN23 (2026-12-22): SDPA attention — bit-identical eval, +6% speed
- Isolated benchmark (work/sdpa_bench.py, does not touch the trainer):
  replacing the eager masked-softmax attention with
  `F.scaled_dot_product_attention(is_causal=True)` in the plain
  TransformerEncoderLayer path gives **1,116 → 1,159 tok/s (+6%)** at
  B4×256 with two trainings co-resident, and **eval-forward is
  bit-identical** (logit max|diff| = 0.00e+00, greedy argmax 0/7,650
  mismatches on val windows).
- Verdict: adopt as the default attention path AFTER the A–S matrix
  finishes (backward kernels may differ at float level, so arms
  mid-matrix must stay on identical code). Benefit is small — FFN and
  embeddings dominate at ctx 256 — recorded so the choice is measured,
  not guessed.

## AN24 (2026-12-22): sandbox resource guard — benchmarks vs trainings
- The SDPA micro-benchmark (2 models + AdamW + backward, OMP=2) ran
  while the t6/t7 trainings were resident on the 2-CPU/4-GB box; both
  training processes died ~08:32 (probable OOM) and the platform
  re-started the chains at 09:25. Seeded configs restarted from step 0
  deterministically — no data corruption, but ~53 min lost.
- Rule: on this VM, run memory/CPU-heavy tests ONLY when ≤1 training
  is resident (or in the gaps between chains); benchmarks get a
  dedicated window. run.cmd now proven to survive restarts (OMP is
  inline in the script, not just the launcher env).

## Contamination gate — FULL LADDER w1–w4 PASSED (2026-12-22 09:59)
- w3: 20,293 .py files, **0 HumanEval signature hits**; w4: 31,711 .py
  files (identical count to the GH-side w4 validation, 230,368,257 B),
  **0 hits**. Combined with the earlier w1+w2 gate (7,621 files, 0
  hits): **59,625 files across all four waves are clean**.
- Method: local re-fetch of the exact codeload sources the GH runners
  use (same scripts), grep for `def has_close_elements`,
  `def truncate_number`, `def below_zero`, `def separate_parentheses`,
  `def filter_by_substring`, `HumanEval`. Artifacts: work/contam/.
- Consequence: wave-3/wave-4 E6 numbers are trustworthy; no re-run
  needed. w5 (fetch_code_corpus_w5.sh) must pass the same local grep
  before its wave is dispatched.

## Matrix row: t6-anchor (2026-12-22 10:19) — first re-armed signal
| metric | t1w2 baseline | t6-anchor | delta |
|---|---|---|---|
| pass | 0/40 | 0/40 | — |
| parse | 8% | 10% (4/40) | +2pp |
| stmt | 0/40 | 0/40 | — (AN14 wall holds) |
| def | 7 | 11 | +4 |
| loop | 17/40 (43%) | **39/40 (97.5%)** | **+54pp** |
| final val | 1.787 | 2.226 | worse (see note) |

- **Anchor-def makes outputs structurally HumanEval-shaped** (loops
  nearly always, more defs) — the largest single-arm structural move
  in the matrix. Semantics unchanged (stmt 0): consistent with the
  data-scale binding (Codex curve, batch-16).
- val 2.226 vs 1.787: anchor presentation changes the train pack but
  val eval runs on the raw stream — treat cross-arm val as
  presentation-sensitive; E6 is the comparable metric (as ever).
- Decision rules: no pass>0 (no ×3-seeds trigger); combine-winner rule
  now tests whether t8 (seg+anchor) keeps the loop gain AND moves
  stmt. Chain P proceeded to t8 COMBO-1 automatically.

## AN26 (2026-12-22): repetition penalty A/B on t6 — NO BENEFIT (struck)
- Clean A/B, same t6 checkpoint, same E6 (40 prompts): control vs
  `--repenalty 1.30` (sign-aware presence penalty over the decode
  window, CTRL/llama.cpp style).
- Result: parse 10% -> 12% (noise), stmt 0 -> 0, def 11 -> 11,
  loop 39 -> 38, pass 0 -> 0.
- Interpretation: t6's degenerate fills (zero-runs, underscore ids,
  string-repetition) reflect missing CONTENT, not greedy-decode
  artifacts — damping literal repeats cannot invent what the model
  never learned. STRUCK as a capability lever; `--repenalty` flag
  stays in the harness (default 1.0) for the day when capability
  makes decode policy binding.
- AN27: chain stages separated by `;` touch their DONE gate even when
  a stage fails (t8 OOM'd, chain still wrote P_DONE). S-chain was
  saved by its second gate (R_DONE). Re-arms must use `&&` or a
  `test -f ckpt` guard before touching DONE. (Root cause of the OOM:
  stacking A/B eval + llama.cpp build on two trainings — AN24
  violated; build kept only while ≤1 training resident.)

## AN28 (2026-12-22): GH job budget headroom + corpus-size correction
- **Budget**: wave-4 r1 shards take 113-117 min of the 360-min job cap
  (~32% utilization) on 4 CPU/16 GB. Wave-5/6 dispatch should raise
  steps/chars ~3x per job (still one mechanism factor per arm: this
  is capacity, not a mechanism change).
- **Corpus correction**: the base w1+w2 pool is **79,011,271 B of .py**
  (7,621 files) — the earlier "255 MB" figure was the full directory
  tree (incl. non-.py and packs). Ladder .py bytes: w1+w2 79 MB,
  w4 230 MB, w5 316 MB, w6 513 MB, w3 (dir1.3 GB, .py ~600-700 MB).
  Sandbox matrix arms train on 5 MB consumed bytes/run from the
  79 MB pool; GH wave shards consume far more (117-min jobs).
- **Post-matrix plan**: after S_DONE, MERGE=1 w3+w4+w5+w6 locally
  (wave boundary) -> new val baseline row -> next arm round (t12+,
  incl. docstring-anchored windows) trains on the ~1.8 GB pool.

## Pre-registered hypothesis (2026-12-22 11:04): t7 E6 = the context test
- E6 prompts median 396 B > ctx 256 → every ctx-256 arm (t1w2, t6,
  t8) evaluates with TRUNCATED docstrings (AN17 doc-close hack exists
  because of this). t7/t5 run ctx 512 → full prompt fits.
- PREDICTION: if context truncation binds at eval, t7's E6 parse/stmt
  must clearly exceed t6's (10%/0%) — possibly the first non-zero
  stmt. If t7 ≈ t6, truncation is NOT the binding eval constraint and
  the wall stays data-scale (batch-16). Either way the row decides
  the next arm. (t7 E6 lands ~11:35.)

## Wave A/B corpus-scale dispatch (2026-12-22 11:18)
- Run A: waves 2-5 (pool w1..w5), steps_per_shard=3000,
  chars_per_shard=12,000,000 (AN28 3x headroom, ~305 min of 360 cap).
- Run B: waves 2-6 (pool w1..w6 = +513 MB PyPI sdists), same budget.
  Cache keys embed flag values (`corpus-<w6>-<w5>-...`) so the two
  pools cannot race-corrupt each other.
- Purpose: corpus-volume A/B at GH scale (+513 MB effect) under equal
  steps — the data-volume lever of batch-16 tested directly.
  Both queue behind wave-4 (ETA ~13:40); completion ~21:00.

## AN30 (2026-12-22): missing stop signal — structural defect, not a mechanism idea
- **Facts**: `generate()` loops `while len(out) < max_new` with NO stop
  condition; `load_code` concatenates files RAW (no boundary byte — the
  earlier "next-file sentinel" note was wrong); E6 harness has no stop
  strings. Measured: 40/40 t6 completions = EXACTLY 512 B (cap-hit).
- **Why it matters**: (a) phone use ("real coding from a normal prompt")
  needs bounded outputs; (b) parse/stmt metrics on truncated bodies
  may undercount capability (AN29 = t6 re-run at --max-tokens 2048).
- **Fix design (standard-practice adoption, NOT a new idea — token LMs
  all have EOS; our raw-bytes design dropped it): 3-line change —
  emit byte 12 (FF) between files in `load_code`; add 12 to
  `CODE_BYTES` (domain_mask auto-includes it); `generate` breaks on
  `nxt == 12` (completion_text already strips b==12). Requires retrain
  — next matrix round. Eval-side: optional generic stop string (HF
  stop_strings style) is decode plumbing like domain_mask/repenalty.

## AN31 (2026-12-22): metric correction — old `loop` was byte-run pathology
- **Defect**: `e6_analyze.py` counted `loop` as `(.)\1{12,}` (a byte
  repeated 13+ times = degeneracy pathology), but the t6 row and
  decision rules read it as loop-CONSTRUCT presence. The t6 "+54pp"
  line is therefore **pathology +54pp**, not structure +54pp.
- **Fix**: analyzer now reports `run` (byte-run pathology, LOWER
  better) and `ctl` (`for|while` presence) separately. Corrected t6
  numbers: **run 39/40 (97.5% pathology), ctl 12/40 (30% construct
  presence)**, def 11, parse 10%. t6rep130: run 38, ctl 9.
- **Baseline caveat**: t1w2's original jsonl was lost (sandbox death
  #2), so its old "loop 17/40" cannot be decomposed; baseline
  structure row = def 7, parse 8% (those metrics were always correct).
- **Decision-rule restatement**: "combine winner" = compare **def and
  parse** (t6: 11/10% vs baseline 7/8% — t6 still ahead, so the t8
  combo arm remains justified); NEVER use `run` as a win metric
  (lower is better; prod 5% vs our ~97%).
- **AN29 result (same t6 ckpt, --max-tokens 2048)**: parse 10→8%
  (noise), stmt 0→0, def 11, run 39/40, ctl 12 — 4× generation budget
  changes NOTHING. Cap-truncation does NOT explain stmt=0; content
  starvation (AN26) confirmed at 4× budget. AN30 stop-fix remains a
  phone-need, not an eval-metric fix.

## Pre-registrations (2026-12-22 11:26): t8-combo and t5-seg
- **t8 (seg-grad128 + seg-anchor + anchor-def, ctx256, 2000 steps)**,
  lands ~11:42: keeps t6's structure if def >= 11 and ctl >= 12;
  **stmt > 0 = surprise-win** (first semantic movement in the matrix);
  stmt 0 = combo adds no semantics over anchor alone (expected —
  AN26/AN29 both say content is missing, not structure).
- **t5 (seg-grad128, ctx512, 2000 steps)**, lands ~13:45: same
  mechanism at the capacity setting; compare val to t7's 1.475
  (t7 final at 4000 steps) and E6 structure to t7's row. If t5 val
  < t7 val at HALF the steps, segmental credit truncation is a
  compute-efficiency win at ctx512.
- t7 lands ~11:49 (step 3550/4000 @ ~3.1 s/step); Q chain E6 flags
  confirmed: limit 40, max-tokens 512, ctx 512, out
  `docs/SCR_E6_t7.jsonl` — the pre-registered context test.

## Matrix rows: t7-ctx512 and t8-combo (2026-12-22 11:45) — the wall cracks
| metric | t1w2 (ctx256) | t6-anchor (ctx256) | **t7 ctx512** | **t8 combo (ctx256)** |
|---|---|---|---|---|
| pass | 0/40 | 0/40 | 0/40 | 0/40 |
| parse | 8% | 10% | 5% (2/40) | **0%** |
| stmt | 0/40 | 0/40 | **1/40 (2%)** | 0/40 |
| def | 7 | 11 | 5 | 11 |
| run (pathology) | 43%* | 97.5% | **12.5% (5/40)** | 60% (24/40) |
| ctl (for/while) | n/a* | 12 | 2 | 11 |
| final val | 1.787 | 2.226 | **1.558 (best final)** | 2.266 |

- *baseline jsonl lost (sandbox death #2) — old "loop 17/40" not decomposable.
- **PREDICTION VERDICT (context test)**: t7 stmt 0 -> **1/40 = the
  first non-zero stmt in the whole matrix** — truncation was binding
  at eval. Pathology collapse (run 97.5% -> 12.5%, near prod's 5%)
  shows the degenerate fills were largely a MID-DOCSTRING CUT artifact:
  at ctx512 the full docstring fits, the model starts AT the body.
- **Comparability caveat (extends AN31)**: parse/def/run/ctl are
  ctx-protocol-dependent (a ctx256 cut mid-docstring inflates restart
  artifacts); **stmt is the only cross-ctx comparable structure
  metric** — and t7 is the only arm above zero.
- **t8 combo STRUCK**: seg-grad128+anchor at ctx256 kept def (11)
  but LOST t6's parse (10% -> 0%) and stmt stayed 0 — the combine
  rule fails; seg-grad does not add semantics at ctx256.
- t7 final val 1.558 vs t1w2 1.787: capacity arm also wins val.
- **Consequence for remaining arms**: t5 (seg-grad128 @ ctx512,
  running) tests whether segmental credit adds anything ON TOP of the
  ctx512 win; t12 (docstring-anchor @256) is now deprioritized —
  full-prompt context beats presentation fixes at 256.

## AN29b (2026-12-22 11:57): t7 at 4x budget — no change either
- t7 @ ctx512, --max-tokens 2048: parse 5%, stmt 1/40, def 5,
  run 7, ctl 3 — IDENTICAL to the 512-cap run; all 40 completions
  still hit the cap (AN30: no stop signal). Extra 1536 bytes add
  nothing. Combined with AN29 (t6): **generation budget is not a
  lever at this capability level — content is the only wall.**

## AN30 FINAL (2026-12-23): stop-signal implemented, validated, landed
- Implementation (`scripts/v2_train_proposer.py` + all four eval
  harnesses), opt-in via `--eos` (train) / `--eos` (eval):
  * `load_code(eos=True)` inserts byte 12 (FF) between files; pack key
    gets an `_eos` suffix so pre-EOS packs stay byte-identical;
  * `set_eos()` adds 12 to `CODE_BYTES` (decode mask) and arms the
    `nxt == 12` break in all three `generate()` paths (plain KV-cache,
    conv joint, convar);
  * completion filters changed from `9 <= b < 128` to
    `(9,10,13) or 32 <= b < 128` — drops the EOS byte, keeps pre-EOS
    output byte-identical (decode never emitted other C0 controls);
  * evals (`v2_humaneval_eval`, `v2_val_eval`, `v2_agentic_eval`,
    `v2_rag_humaneval`) take `--eos` so checkpoints trained with the
    separator decode it as a stop signal.
- Validation (T-EOS micro-run, 250 steps / 400 KB / d192 L2, sandbox):
  pack byte-12 count **66 (eos) vs 0 (non-eos)** — insertion exact,
  boundaries land after newline-terminated files; control decode with
    EOS off runs to the cap and can never emit 12; eos-on decode can
    stop early (break path live). The 250-step micro-model rarely
    PICKS 12 (66 boundaries = 0.017% of bytes — sparse signal at this
    scale); GH-scale shards see ~1,000 boundaries each, so learning is
    expected there. **Next fleet dispatch trains with `--eos`.**
- Scope note (honest): EOS marks FILE boundaries — it bounds outputs
  (phone need, E7 file-writing) but does not by itself stop E6 body
  completion (a function is not a file end). E6 stop stays the
  protocol cap.

## AN32 (2026-12-23): the wall has a name — prompt→body identifier binding
- New diagnostic `scripts/e6_failure_taxonomy.py` classifies every
  stored E6 completion by the FIRST broken link of the capability
  chain: doc-closure → **param binding** → parse → target-statement →
  semantics → pass. Pure jsonl+AST measurement, no model, no claim
  contamination (internal diagnostic like byte_class_acc).
- Chain results (first broken link, % of 40-task rows):
  | arm | bind | parse | stmt | sem | pass |
  |---|---|---|---|---|---|
  | t7 ctx512 | **92.5%** | 7.5% | — | — | 0 |
  | t6 anchor | **92.0%** | 8.0% | — | — | 0 |
  | t8 combo | **97.5%** | 2.5% | — | — | 0 |
  | prod +marker+line-head | **87.5%** | 5.0% | 5.0% | 2.5% | 0 |
- Reading: 87-98% of completions never reference a SINGLE signature
  parameter in the body. The model writes code-shaped text from the
  wrong universe: invented identifiers (`separe_parent_parent…`),
  doctest echoes (`>>> make_palindome('a','a')` loops), prose. The
  chain does not "almost pass" — it breaks at the first semantic
  link. This sharpens AN14 (body semantics) to a measurable target:
  **in-context identifier binding** (copy the prompt's names into the
  body), the same wall tiny-python-llm reports independently (seen
  names 55.6% vs new names 27.4% top-1).
- Cross-check: taxonomy's parse-pass counts match e6_analyze exactly
  (t7 2/40, markerline 36/40) — definitions reconciled.
- Consequences for the matrix: presentation levers move parse/stmt
  but nothing has ever moved BIND. Candidate levers ordered by prior:
  (a) scale/data (Wave E, running), (b) t13 anchor@512 (running —
  anchors put the signature+params at window start, directly in the
  copy path), (c) a standing bind-probe metric (synthetic prompts
  with distinctive param names) to track binding across arms without
  touching the external benchmark.

## AN33 (2026-12-23): the fleet becomes the lab — arm-hunt workflow
- **Problem**: the matrix's experiment arms ran as SEQUENTIAL sandbox
  chains (A-S: hours each on 2 CPUs) while the 20-VM fleet only ever
  ran data-sharding training. The user's directive: split the work
  across all 20 VMs — "1 hour → 1h/20" — inventing the mechanism if
  needed.
- **Build**: `.github/workflows/v2-arm-hunt.yml` +
  `scripts/arm_hunt_job.py` — one matrix job PER ARM (train → E6-40 →
  analyzer + bind taxonomy, serial inside the job), arms parallel up
  to the concurrency cap; a 20-arm wave = ONE wall-clock wave. Arm
  configs are JSON (defaults in the driver), corpus waves are
  run-level so the wave stays the controlled background. Results:
  per-arm artifacts + a merged markdown table in the step summary,
  force-pushed to the `arm-results` branch (git courier — the artifact
  CDN is unreachable from the sandbox).
- **Smoke-tested locally** (mini arm: 30 steps / 200 KB / d128 L2 /
  E6-3): train→eval→analyzer→taxonomy→staging all green; the test
  surfaced a real bug first — the three eval harnesses hardcoded
  d=384/L=6 (no `--d/--layers`), so any non-default-width checkpoint
  failed to load. Fixed across `v2_humaneval_eval`, `v2_rag_humaneval`,
  `v2_agentic_eval`.
- **Bind probe** (`scripts/bind_probe.py`): standing diagnostic for
  AN32's wall — synthetic generic prompts with nonce vs common
  parameter names; nonce mentions prove COPY from context (cannot come
  from pretraining), common-vs-nonce gap = the seen/new asymmetry
  tiny-python-llm reports. Internal diagnostic only (byte_class_acc
  class — external benchmarks carry every claim).
- **Sequencing**: Wave E (run 51250700310, ctx512 era, w1-w6, 3000
  steps × 20 shards) owns the fleet; arm-hunt waves dispatch after its
  shards complete. Local sandbox keeps exactly one training resident
  (AN24): t13 chain now, t9-shuffle next.

## AN34 (2026-12-23): function-EOS — the structural E6 lever (implemented, validated)
- **Idea lineage**: parked prior-art pass (batch-20 C26' family:
  "func-level packing, newline anchors — no verbatim occupant,
  PARKED") + AN30's file-level EOS + AN32's bind wall. Legal under the
  protocol: function boundaries are SYNTAX (same ISA class as
  tokenisation); no task knowledge, no solver, raw data only.
- **Mechanism** (`load_code(eos_func=True)` / trainer `--eos-func`):
  byte 12 before every top-level `def`/`class`/`async def` (file
  boundaries too, deduped — never two 12s in a row). Two effects:
  1. **every training window now spans the docstring→body
     transition** — the exact pattern E6 asks for, without anchor
     windowing (which biased val and didn't move stmt);
  2. **the stream teaches "complete function → stop"**: at decode the
     model writes the body, then P(12 | complete-body) fires → clean
     bounded output. The model must JUDGE body-completeness to earn
     the low-loss continuation — semantics trained as structure.
  E7 note: function-EOS + break-on-12 stops after ONE function; for
  multi-function file writing the eval side will later need a
  strip-don't-break mode (deferred until E7 re-run).
- **Validation** (sandbox, 300 KB shuffled pack): 113 top-level defs
  in the stream, **113/113 preceded by `\n`+12** (0 missing), all 147
  byte-12s sit after newlines, pack key `_eosf` isolated from `_eos`
  (precedence bug found+fixed: eos_func must win the suffix or an
  eos-only pack gets reused). Decode-side mechanics = AN30's validated
  path (same byte, same break).
- **Pre-registered prediction**: t14 (t7-config + `--eos-func`,
  ctx512) on E6-40 → stmt > 1/40 (t7's row) and bind-fail < 92.5%
  (AN32 row) if the structural hypothesis is right; run-pathology
  should stay near t7's 12.5%. stmt 0 and bind unchanged = structural
  windowing is NOT the missing link → capacity/scale become the only
  live levers (w1-cap512, Wave E).
- Local queue after t13: **t14 first** (highest expected information),
  then t9-shuffle (decision rule).

## Runbook — post-Wave-E sequence (2026-12-23, mechanical execution)
Wave E = run **51250700310** (ctx512, w1-w6, 3000 steps × 20 shards,
rounds=1; shards ETA ~10:15 UTC, then aggregate → val).
1. `gh run view 51250700310` — when `val` succeeds, dispatch
   **V2 shard eval**: `train_run=51250700310 arch=plain ctx=512
   shards_json=[0..19] max_tokens=512` → merged E6-164 on the
   `e6-results` branch → run `e6_analyze` + `e6_failure_taxonomy`
   locally on the merged jsonl (the AN32 chain row for the era model).
2. Ship the averaged ckpt: **V2 artifact courier**
   (`train_run=51250700310 artifact=proposer-r1-avg`) → fetch from
   `model-artifacts` → local `bind_probe` + E7 agentic run
   (`--tasks pdf,csv,refactor --byte-format`, pypdf/reportlab
   installed) — the H4/H5 corpus-diversity tests (Wave E includes
   pypdf/reportlab for the first time with the AN9 merge fix).
3. Dispatch **V2 arm hunt** with wave-1 arms (design table in
   V2_IDEAS.md "Arm-hunt wave-1"): w1-cap512, w1-seg512, w1-eos,
   w1-seed1, w1-seed2, w1-dedup — all `wave2..6=true` to match Wave E.
4. Local (one resident, AN24): t13 (running, ETA ~13:00) → E6-40 +
   taxonomy + bind_probe → **t14 = t7-config + `--eos-func`**
   (pre-registered prediction in AN34) → t9-shuffle if still needed.
5. Decision point after wave-1 table: if ANY arm stmt > 1/40 → ×3
   seeds + full-164; if all ≤ 1/40 → the binding constraint is
   confirmed at data/capacity scale → plan the ~50M d768 arm on the
   wave-4+ corpus (AN11 gate) as the next fleet era.
