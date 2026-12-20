# WEFT — Weightless Executable Field Theory

**An intelligence paradigm with no weights, no gradients, and no neural
architecture — trained on raw data in ~25 seconds on a free CPU, and tested
against MiniCPM5-2B (2.52B-param deep-thinking LLM) on genuine external
reasoning benchmarks: 10-task macro 40.5 % vs 25.6 %, with the model on
disk at 5.27 MB vs 1.56 GB.**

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
* `docs/ITERATIONS.md` — the experiment log, including falsified attempts.
* `docs/POCKETPAL.md` — the GGUF deliverable and the on-device plan.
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

See `docs/RESULTS.md` (generated from `baselogs/`). Highlights:

| | WEFT | MiniCPM5-2B |
|---|---:|---:|
| 10-task macro accuracy | **40.5 %** | 25.6 % |
| word sorting / web of lies / 3-step arithmetic | **100 % / 100 % / 100 %** | 8.6 % / 53.9 % / 0 % |
| model size / peak RSS | **5.27 MB / 430 MB** | 1.56 GB / 2.62 GB |
| learning | **25 s from raw text** | offline pretraining |

## The GGUF deliverable

**Direct download:**
**https://github.com/agentprojectai/new-ai/releases/download/v0.2.0/weft.gguf**
(23 MB container; the pickled runtime state alone is 5.27 MB).

`python3 scripts/export_gguf.py --out work/models/weft.gguf --verify`
writes the trained weightless state as a standard GGUF (`architecture
= weft`); the `publish-gguf` workflow does the same on CI and attaches
the file to release **v0.2.0** (the dev sandbox cannot reach
`uploads.github.com`). Stock llama.cpp/PocketPal refuse unknown
architectures by design — the runtime port is specified in
`docs/POCKETPAL.md`.
