# External evaluation datasets (standing requirement)

Final model evaluation must use external datasets, not the synthetic
fitness tasks used during evolution. The synthetic tasks remain only the
evolution environment.

Verified public sources (checked 2026-12-26):

- **BBH (BIG-Bench Hard)**: https://github.com/suzgunmirac/BIG-Bench-Hard
  Task JSON files are under `bbh/` in that repository.
- **MMLU-Redux**: code repository https://github.com/aryopg/mmlu-redux
  and dataset repository https://huggingface.co/datasets/edinburgh-dawg/mmlu-redux
  (3,000 manually re-annotated questions across 30 subjects).
- **GSM8K**: https://github.com/openai/grade-school-math
  Test data: `grade_school_math/data/test.jsonl` in that repository.
- **BIG-bench**: https://github.com/google/BIG-bench
  Task definitions are under `bigbench/benchmark_tasks/`.

CPU preparation plan: download and validate these sources during idle
CPU time, cache them outside Git unless a small manifest is needed, and
keep all benchmark text out of ontogeny training. Final evaluation should
report the dataset, split, prompt format, and raw predictions/logs.

CPU cache note: the aryopg/mmlu-redux repository archive also contains 57
CSVs (5,700 rows), with mixed comma/semicolon delimiters and latin-1
encoding. That is not the official 30-subject x100 MMLU-Redux subset;
select and validate the official subset before any final MMLU-Redux score.
Raw cache files remain under /tmp/external_eval_cache and are not committed.
