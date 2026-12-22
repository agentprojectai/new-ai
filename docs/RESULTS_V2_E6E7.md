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

## Update 2026-12-22 (post wave-2/3, production checkpoint)

| system | E6 pass@1 | notes |
|---|---|---|
| MiniCPM5-2B (bar) | 127/164 = 77.4 % | likely HumanEval-contaminated (AN8) |
| prod federated (val 1.262) | **0/164** full / 0/40 local | run 50970518179 via e6-results |
| prod + `# solution:` marker | 0/40 | AN12 |
| t1_c256 (val 2.406) | 0/40 | AN10 |
| t1_c512 (val 2.602, fit 72 %) | 0/40 | AN10 — ctx lever dead |

| system | E7 (byte-format harness) |
|---|---|
| prod federated | 0/3 (pdf, csv, refactor) |
| t1_c256 @1200 tok (earlier) | 1/3 |

Findings: val NLL halved (2.406→1.262) with zero E6 movement (AN7);
presentation levers (prompt fit, boundary marker) falsified (AN10/12);
**corpus growth never actually engaged before today** (merge no-op,
AN9) — wave-3 (20 VMs, real 1.4 GB corpus) + t9 are the first genuine
data-diversity tests. Decision gate for a 50M-param fleet arm in AN11.
