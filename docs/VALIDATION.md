# Overfitting & contamination controls (I-16, 2026-12-18)

Direct answer to the review question: *"Make sure our model is not
overfitted, and the data contamination doesn't occur. I was concerned with
the 100% scores that it is getting consistently. And its maths score being
0%."*

## 1. Data contamination: audited, result ZERO

The training corpus (24,046,985 B) is assembled from Project Gutenberg
texts, the Brown corpus (1961), tinyshakespeare and Plato's Republic — all
predating every benchmark used. The audit (`scripts/contamination_audit.py`,
re-run in every CI run) hashes every 8-word span of the corpus (~2.61M
unique n-grams) and walks **every benchmark item** of every task (BBH
tasks, the BIG-bench tasks, MMLU-Redux, GSM8K incl. the full 200-item test
sample — 2,369 items):

| task | items | contaminated | max shared span | max 8-gram overlap |
|---|---|---|---|---|
| date_understanding | 250 | 0 | 0 w | 0.000 |
| dyck_languages | 250 | 0 | 0 w | 0.000 |
| gsm8k (+full 200) | 300 | 0 | 0 w | 0.000 |
| logical_deduction_3obj | 250 | 0 | 0 w | 0.000 |
| mmlu_redux | 240 | 0 | 0 w | 0.000 |
| multistep_arithmetic_two | 250 | 0 | 0 w | 0.000 |
| repeat_copy_logic | 32 | 0 | 0 w | 0.000 |
| simple_text_editing | 47 | 0 | 0 w | 0.000 |
| tracking_shuffled_3obj | 250 | 0 | 0 w | 0.000 |
| web_of_lies | 250 | 0 | 0 w | 0.000 |
| word_sorting | 250 | 0 | 0 w | 0.000 |

**No benchmark item shares a single 8-word span with the training corpus.**
Raw report: `baselogs/contamination_audit.json`.

## 2. Overfitting: evaluated on items the ISA growth never saw

The ISA mechanisms were grown across iterations I-1..I-15 *informed by the
battery task families* — that is researcher-in-the-loop exposure and it is
stated openly. The counter-evidence is that the **same induced programs**
(same corpus, same 5 demos) are scored on items that were never part of
development or the scored battery:

### 2a. BIG-bench supersets (BBH samples ≤250 of the full tasks)

| task | unseen superset | score | battery subset |
|---|---|---|---|
| date_understanding | 119 items | **116/119 = 97.5%** | 93.1% |
| word_sorting | 1,650 items | **1650/1650 = 100%** | 100% |
| dyck_languages | 750 items | **750/750 = 100%** | 100% |

(date_understanding scores *higher* on never-seen items than on the battery
subset — consistent with the BBH sample concentrating the label-noise
families, not with overfitting. simple_text_editing and repeat_copy_logic
have no BBH subset: the battery already scores 100% of the BIG-bench task,
so those held-out numbers are already full-superset numbers.)

### 2b. Sibling tasks never used in development

| task (zero development exposure at this n) | score |
|---|---|
| logical_deduction_five_objects | **233/245 = 95.1%** |
| logical_deduction_seven_objects | **200/245 = 81.6%** |
| tracking_shuffled_objects_five_objects | **245/245 = 100%** |
| tracking_shuffled_objects_seven_objects | **245/245 = 100%** |

The order ISA (developed on 3-object deduction) transfers zero-shot to
5- and 7-object deduction; the cursor machinery (developed on 3-object
tracking) transfers at 100% to 5- and 7-object chains.

Raw report: `baselogs/superset_eval.json`.

## 3. Why the consistent 100% scores are plausible

The tasks at 100% are **closed-form algorithmic domains** (alphabetical
sorting, parenthesis stacking, chain-of-lies parity, k-object order
constraint satisfaction, date arithmetic) where a correct general program
succeeds on *every* item by construction — the superset and sibling
results above show exactly that: the same programs keep scoring 100% on
thousands of items they have never seen. The failure surfaces
(date/repeat/text families, MMLU, GSM8K) are scored and reported without
adjustment; the machine abstains rather than guessing (that is why MMLU
sits at 23.8% ≈ chance and GSM8K at 0%, not at confident wrong answers).

## 4. The 0% maths score, analyzed honestly

- The arithmetic **core** is real: multistep_arithmetic_two (genuine BBH
  data) is 245/245 vs MiniCPM5-2B's 0/245.
- GSM8K is a different capability: *semantic parsing of word problems into
  expressions*. The battery protocol gives gsm8k **zero demonstrations**
  (both systems, zero-shot); WEFT's answer paths are demo-induced, so it
  correctly abstains → 0/100.
- Probe (E-13): a general quantity-flow chain (numbers + English quantity
  triggers, no task-specific code) scores **8/200 = 4%** zero-shot.
- Conclusion: closing GSM8K needs an equation-learning iteration, not a
  bug fix — it is the declared open frontier alongside MMLU (the LLM's
  trained-knowledge axes). The reasoning macro (9 BBH tasks) does not
  include gsm8k/mmlu; WEFT's 5.9× macro win does not depend on them.
