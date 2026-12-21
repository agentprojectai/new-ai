# V2 E6/E7 comparison (auto-collected)

## E6 — official HumanEval pass@1

| system | passed | pass@1 |
|---|---|---|
| MiniCPM5-2B (baseline) | 127/164 | 77.4 % |
| ours plain@256 (small) | 0/164 | 0.0 % |
| ours conv@1024 (small) | 0/164 | 0.0 % |

## E7 — agentic tasks (pdf, csv, refactor)

| system | solved | detail |
|---|---|---|
| MiniCPM5-2B (baseline) | 1/3 | csv: n, pdf: n, refactor: Y |
| ours plain@256 (small) | 0/3 | csv: n, pdf: n, refactor: n |
| ours conv@1024 (small) | 0/3 | csv: n, pdf: n, refactor: n |
| e7_minicpm_700tok.jsonl | 2/3 | csv: Y, pdf: n, refactor: Y |
