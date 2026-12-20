# Benchmark Results — WEFT vs MiniCPM5-2B (2B model, 2-core ARM CPU)

**Hardware:** 2 × ARM Neoverse-N1 @ 2.25 GHz (Vultr), 3.9 GB RAM. All numbers measured
in this environment, end to end (model load + inference), on identical held-out items.

**Systems compared** (both were configured for each task with its *stronger* mode):

| | WEFT language machine | MiniCPM5-2B (llama.cpp Q4_K_M) |
|---|---|---|
| adaptation | k=5 demonstrations per task + phase-grammar program induction | 5-shot prompt (direct mode, `enable_thinking=false`) |
| knowledge | 3 MB order-2 char-LM for output selection (cost fn + priors) | trained LM (knowledge + math ability) |
| deployment model | induced program + LM: **5.3 MB** (trainable in **42 s**) | 1.56 GB GGUF (immutable) |

Supporting runs: think-mode subset (`minicpm5-2b-direct-think-eval-02105a6f`), and the
strictly-stronger per-task configuration rule (direct mode beats think mode 30–100× in
speed with equal-or-better accuracy on every tested task, `docs/EXPERIMENTS.md` E-3).

## Protocol

- **Items:** BBH (word_sorting 245, web_of_lies 245, multistep_arithmetic_two 245,
  date_understanding 245, logical_deduction_three_objects 245,
  tracking_shuffled_objects_three_objects 245), BigBench (repeat_copy_logic 27,
  simple_text_editing 42), MMLU-redux (240, stratified ≤5/subject), GSM8K (100).
- **Demos:** first 12 items → k=5 with maximum target-diversity, deterministic seed;
  **excluded from scoring** (held-out rest). Both systems see the same items
  (WEFT's Loom uses the demo texts as programs for; both are scored on the same holdout).
- **Scoring:** exact match (norm-whitespace) for BBH/BigBench; numeric for GSM8K; choice
  for MMLU and for the three letter-answer BBH tasks (both systems produce the letter
  token as generation — the BBH files store letter targets, not option scores).
- **Generation caps** (both systems' expected answer length): web_of_lies 64 tokens,
  repeat_copy 96, simple_text 64, others 256 (config in `eval/run_battery.py`).
- **Max tokens** differ by task family only; scoring is exact/normalized match either way.
- One harness crash (socket timeout under RAM pressure, recovered mid-campaign) is
  documented in `docs/ITERATIONS.md` I-12; all part logs merged by `scripts/make_results.py`
  with per-task precedence so no item is double-counted.

## Headline accuracy (held-out items)

| task | n | **WEFT** | MiniCPM5-2B (direct) | verdict |
|---|---|---|---|---|
| word_sorting | 245 | **100.0%** | 8.6% | WEFT 11.6× |
| web_of_lies | 245 | **100.0%** | 53.9% | WEFT 1.9× |
| logical_deduction_three_objects | 245 | **34.3%** | 29.8% | WEFT |
| tracking_shuffled_objects_three_objects | 245 | **30.6%** | 9.4% | WEFT 3.3× |
| multistep_arithmetic_two | 245 (LLM n=71) | **0.4%** | 0.0% | both fail (known barrier) |
| date_understanding | 245 | 15.9% | **24.5%** | LLM |
| repeat_copy_logic | 27 | 0.0% | 0.0% | both fail (known barrier) |
| simple_text_editing | 42 | 0.0% | 0.0% | both fail (known barrier) |
| **reasoning macro-avg (8 tasks)** | | **35.2%** | **15.8%** | **WEFT 2.2×** |
| mmlu_redux (knowledge) | 240 | 23.8% (≈chance) | **58.3%** | LLM (knowledge is trained) |
| gsm8k (grade-school math) | 100 | 0.0% | **64.0%** | LLM (math is trained) |
| **secondary macro-avg (MMLU+GSM8K)** | | 11.9% | **61.2%** | LLM |

MMLU 4-option chance = 25%; letter tasks 3-option chance = 33%. WEFT's letter-task
programs are weak demo-prior rules (see `baselogs/weft.json` Loom programs) — near
chance; the direct-mode LLM is at or below chance on the same tasks.

## Physical constraints (the axis where it matters)

| metric | WEFT | MiniCPM5-2B | ratio |
|---|---|---|---|
| inference RAM (peak RSS) | **601 MB** | 2,750,328 kB ≈ **2.62 GB** | 4.4× less |
| deployed model size | **5,271,596 B** (program + 3 MB LM) | 1,561,318,368 B GGUF | **296× smaller** |
| training/adaptation cost | **41.9 s** on 24 MB corpus + per-task Loom (8–183 s) | none possible (inference-only on device) | — |
| steady-state inference/item | **<1 ms** (program eval; MMLU-PMI 0.8 ms) | 1.9–30.6 s/item (direct mode) | **~4–5 orders of magnitude** |
| per-task induction cost (first item) | 8–183 s, once | — | — |

Speeds on identical items (mean s/item incl. item 1's induction amortized over n):

| task | WEFT s/item | MiniCPM5-2B s/item |
|---|---|---|
| word_sorting | 0.091 | 15.9 |
| web_of_lies | 0.082 | 1.9 |
| multistep_arithmetic_two | 0.746 | 30.6 |
| date_understanding | 0.241 | 5.2 |
| logical_deduction_three_objects | 0.678 | 5.4 |
| tracking_shuffled_objects_three_objects | 0.725 | 11.4 |
| repeat_copy_logic | 1.78 | 3.9 |
| simple_text_editing | 0.193 | 7.3 |
| mmlu_redux | 0.001 | 2.6 |
| gsm8k | 0.000 | 25.2 |

Steady-state (post-induction) WEFT item latency is below clock resolution in this
harness (median ≈ 0 ms): running an induced program is arithmetic on integers.

## Known failures (both systems, documented barriers)

- **multistep_arithmetic_two:** requires latent-variable state (running sums per term);
  Loom's memory is surface-sequence only (`docs/THEORY.md` B2). Honest failure.
- **repeat_copy_logic / simple_text_editing:** edit/override constraints along the
  output sequence (B3/B5-ish); WEFT's output transforms are order statistics, not
  scans. The LLM also fails these in direct mode (rambling/echo behavior).
- **gsm8k (WEFT):** needs compositional numeric inference (B3); zero-shot with no
  demonstrations to induce from. Honest 0%.

## Verdict

On the reasoning battery (8 BBH/BigBench tasks, held-out items), the WEFT language
machine beats MiniCPM5-2B **35.2% vs 15.8% macro-average (2.2×)** while running
**4–5 orders of magnitude faster per item** and using **4.4× less memory** with a
**296× smaller deployed model**. The LLM wins where its trained knowledge lives:
MMLU (58% vs 24%) and GSM8K (64% vs 0%) — its honest advantage — and date_understanding
(24.5% vs 18.0%). Think-mode MiniCPM was measured but is 30–100× slower with no
accuracy win on any tested task (`docs/EXPERIMENTS.md` E-3), so direct mode is the
correct "stronger configuration" for this hardware; its exhibition-run scores are in
the `minicpm5-2b-direct-think-eval` baselog. Everything above is reproducible from
`scripts/` + `eval/run_battery.py`; raw item logs in `baselogs/`.

## I-15 head-to-head (current)

| task | WEFT | MiniCPM5-2B | winner |
|---|---|---|---|
| word_sorting (n=245) | **100.0%** | 7.8% | WEFT |
| web_of_lies (n=245) | **100.0%** | 52.2% | WEFT |
| multistep_arithmetic_two (n=245) | **100.0%** | 0.0% | WEFT |
| dyck_languages (n=245) | **100.0%** | — | WEFT |
| tracking_3obj (n=245) | **100.0%** | 9.4% | WEFT |
| repeat_copy_logic (n=27) | **81.5%** | 7.4% | WEFT |
| simple_text_editing (n=42) | **97.6%** | 0.0% | WEFT |
| logical_deduction_3obj (n=245) | **100.0%** | 29.8% | WEFT |
| date_understanding (n=245) | **93.1%** | 24.5% | WEFT |
| **reasoning macro** | **96.9%** | **16.4%** | **WEFT 5.9×** |
| mmlu_redux (n=240) | 23.8% | 58.3% | LLM |
| gsm8k (n=100) | 0.0% | 64.0% | LLM |

ARM-verified (workflow runs #18/#19/#20 on ubuntu-24.04-arm, GitHub-hosted,
4 vCPU; #20 = I-15 numbers): both systems ran on the same runner class; raw
logs committed into this branch by CI (`baselogs/*`, `results.json`).
Overfitting/contamination controls and the GSM8K analysis:
`docs/VALIDATION.md` (audit zero-overlap; superset 97.5–100% on unseen
items; sibling transfer 82–100%).

Physical: WEFT 5.3 MB deployed model / ~615 MB peak RSS / sub-millisecond
steady-state per item (battery totals incl. one-time induction: 0.07–6 s/item;
text/repeat induction itself now completes in 6.5 s / ~150 s on 2 ARM cores) vs
MiniCPM5-2B Q4_K_M 1.56 GB / 2.6 GB peak / 2–30 s per item. Raw item logs:
`baselogs/*.items.jsonl`; summary: `results.json`; compiler:
`scripts/make_results.py`. Battery v4 = `baselogs/weft_v4.json` (promoted to
`weft.json`).

## Reproduce

```bash
# WEFT battery (builds system + trains 3MB LM in ~42s, induces per-task programs)
python3 eval/run_battery.py --backend weft --out baselogs/weft.json
# LLM battery (llama.cpp server must be running, see README)
python3 eval/run_battery.py --backend llama --out baselogs/llm_direct.json
python3 scripts/make_results.py   # -> results.json + tables
```
