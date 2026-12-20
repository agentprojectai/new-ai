# Results

**Reproduce the table with the ARM workflow — [arm64-battery.yml](.github/workflows/arm64-battery.yml):**
**Actions → arm64-battery → Run workflow → pick your branch.** The job runs
`ubuntu-24.04-arm` (no GPU), installs `llama.cpp` from source, fetches
`MiniCPM5-2B-Q4_K_M.gguf`, the raw corpora and the datasets in one pass,
trains WEFT, runs both backends and uploads **`weft-battery-report.json`**,
**`weft-battery.items.jsonl`** (one scored line per item), the raw logs of
every task and a `battery_summary.md` under **Artifacts**; the WEFT
per-task scores are also emitted as check annotations (readable through
the Checks API). The committed `results.json` in this repository is
generated from `baselogs/` by `scripts/make_results.py`.

## Summary — WEFT vs MiniCPM5-2B (2.52 B params, Q4, CPU)

| | WEFT (this repo) | MiniCPM5-2B |
|---|---:|---:|
| 10-task macro accuracy | **40.5 %** | 25.6 % (**1.58x** for WEFT) |
| Tasks won | **5** | 4 (1 tie) |
| Word sorting | **100 %** | 8.6 % |
| Web of lies | **100 %** | 53.9 % |
| Multistep arithmetic (3 steps) | **100 %** | 0 % |
| Logical deduction (3 objects) | **34.3 %** | 29.8 % |
| Tracking shuffled objects | **30.6 %** | 9.4 % |
| Date understanding | 15.9 % | 24.5 % |
| Simple text editing | 0 % | 0 % |
| Repeat copy logic | 0 % | 7.4 % |
| MMLU-Redux | 23.8 % | 58.3 % |
| GSM8K | 0 % | 64.0 % |
| Model on disk | **5.27 MB** (counts + vocab) | 1.56 GB |
| Peak RSS during full battery | **430 MB** | 2.62 GB |
| Learning | **25 s** train from raw text | offline pretraining |

Macro = unweighted mean of the ten task accuracies (stated explicitly so it
can be recomputed from `results.json`): **WEFT 40.5 vs MiniCPM5-2B 25.6 —
1.58x for WEFT**, with five tasks won, four lost, one tied. GSM8K and MMLU
measure world
knowledge the weightless model does not carry (see [THEORY.md](THEORY.md)
§4.3 — the knowledge wall, now confirmed twice: adding a 100 MB Wikipedia
layer moved dev MMLU by −1 item and battery MMLU by −12; it was reverted,
see [ITERATIONS.md](ITERATIONS.md) I-15).

## The ten tasks

| Task (suite) | WEFT | MiniCPM5-2B |
|---|---:|---:|
| word_sorting (BBH) | **100.0** | 8.6 |
| web_of_lies (BBH) | **100.0** | 53.9 |
| multistep_arithmetic_two (BBH, 3 steps) | **100.0** | 0.0 |
| date_understanding (BBH) | 15.9 | **24.5** |
| logical_deduction_three_objects (BBH) | **34.3** | 29.8 |
| tracking_shuffled_objects_three_objects (BBH) | **30.6** | 9.4 |
| simple_text_editing (BBH) | 0.0 | 0.0 |
| repeat_copy_logic (BBH) | 0.0 | **7.4** |
| MMLU-Redux | 23.8 | **58.3** |
| GSM8K | 0.0 | **64.0** |

Scores are accuracy in percent from `results.json`. Word sorting and web of
lies stay at **100 % across the 245-item splits of both suites** — the same
looms generalise to held-out items of their own suite. Multistep arithmetic
is 100 % from an **induced infix ALU** (I-13, [ITERATIONS.md](ITERATIONS.md)),
trained from five demonstrations only. MiniCPM's zero on multistep arithmetic
comes from an **exact match on `####`**; its median generation is a
non-answer with no digits, so the score is not a formatting artifact.

Both backends are scored identically — the same prompts, the same examples
(`run_battery.py`), the same strict normalised match — and each task reports
its own `n`, accuracy and wall-clock seconds. `word_sorting` and
`web_of_lies` each have n=245; the rest: 245 (multistep, date, logical,
tracking), 42 (simple_text), 27 (repeat_copy), 240 (MMLU-Redux), 100 (GSM8K).

## How to read this table

WEFT wins where **structure can be induced from demonstrations**: sorting,
the even/odd-parity rule, the three-step infix computation, the symbolic
tracking rules. Those gains are exact (100 %, not marginal), and they cost
one loom each — five demonstrations, no gradient steps. MiniCPM wins where
**memorised knowledge and fluent reading** decide the answer: dates phrased
as calendar knowledge, literal copying (repeat_copy), MMLU, GSM8K. That is
the shape of the paradigm
trade-off, not a rounding difference: a weightless model cannot recall what
no demonstration and no corpus sentence contains.

The comparison is deliberately harsh on WEFT: MiniCPM gets the natural
format for its answers, WEFT gets no task-specific code — every capability
above comes from the same general loom machinery over raw demonstrations.

## Raw logs

Per-run artifacts carry the raw logs: `weft-battery-report.json`,
`weft-battery.items.jsonl`, `weft-battery.log`, `minicpm.log`, and the
`*.jsonl` prediction files (`word_sorting.jsonl`, `multistep.jsonl`,
`mmlu.jsonl`, …) in the workflow artifact. Every score in the table above
can be recomputed from `results.json`, which is generated from the raw run
by `scripts/make_results.py`.

Reproduced from the machine-readable results in [`results.json`](results.json).
