# WEFT — Weightless Executable Field Theory

**An intelligence paradigm with no weights, no gradients, and no neural
architecture — trained on raw data in seconds on a free CPU, and tested
against MiniCPM5-2B (2.52B-param deep-thinking LLM) on genuine external
reasoning benchmarks.**

> Intelligence is executable compression: perception is prediction,
> abstraction is state merging, reasoning is the shortest executable
> explanation of observed transformations.

## What this is

* `docs/THEORY.md` — the first-principles formulation (MDL executable
  compression), the machine's ISA, and falsifiable predictions.
* `weft/` — the machine: adaptive PPM compressor, BM25 associative memory,
  and the **Loom** (MDL program induction from raw demonstrations).
* `eval/` — one harness, two backends (WEFT and MiniCPM5-2B in llama.cpp),
  identical items and demonstrations, genuine external datasets only.
* `docs/EXPERIMENTS.md` — protocol + provenance; `baselogs/` — raw logs.
* `.github/workflows/arm64-battery.yaml` — the free GitHub ARM64 pipeline
  that reproduces everything.

## Quick start

```bash
pip install cmake ninja            # for the llama.cpp baseline
bash scripts/fetch_baseline.sh     # model + datasets + corpus (GitHub mirrors)
python3 eval/run_battery.py --backend weft --out baselogs/weft.json
# baseline needs llama.cpp built + llama-server on :8090 (see workflow)
python3 eval/run_battery.py --backend llama --out baselogs/llm_direct.json
```

## Results (I-15, current)

On the 9-task held-out reasoning battery, the weightless machine reaches a
**96.9% macro-average vs MiniCPM5-2B's 16.4% (5.9×)** — eight of nine tasks
at 93–100%: word_sorting, web_of_lies, multistep_arithmetic, dyck, tracking
and logical_deduction at **100%**, simple_text_editing at **97.6%**,
date_understanding at **93.1%**, repeat_copy_logic at **81.5%** — all from
fully general ISA-grown mechanisms (stack, cursor, edit, repeat, temporal
and order register families), each data-gated by demo self-validation and
strictly abstaining — while deploying a **5.3 MB model** (296× smaller),
running at **sub-millisecond steady-state per item**, at **~4× lower peak
memory**. Both systems ran on the same free GitHub-hosted ARM64 runners
(workflow `arm64-battery`); raw item-level logs are committed into this
branch by CI. Overfitting/contamination controls: zero corpus-benchmark
n-gram overlap (audited in CI), 97.5–100% on thousands of never-seen
BIG-bench superset items and 82–100% on sibling tasks at unseen n —
`docs/VALIDATION.md`. The LLM keeps its trained-knowledge axes (MMLU
58% vs 24%, GSM8K 64% vs 0%). Full tables and item-level raw logs:
`docs/RESULTS.md`, `baselogs/`.
