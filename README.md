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

## Results

See `docs/RESULTS.md` (generated from `baselogs/`).
