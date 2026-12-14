# CI smoke-test logs

Each platform job writes a full transcript (`*.log`) and machine-readable measurements (`*.json`) under this directory. GitHub Actions uploads them as separate `pocketlm-<runner>-logs` artifacts after every matrix job, including failed test runs. Artifacts are retained for 90 days. The same stdout is available in the job's normal Actions log.

To download: open the repository's **Actions** tab, select **CPU-only ARM smoke tests**, open a workflow run, then download the artifact for the runner you want. The report records OS, architecture, Python version, tests, train time, compressed model size, evaluation perplexity, sample output, and total elapsed time.

The generated per-run logs are intentionally not committed: runners produce different timings, and having each job push commits would risk racing with contributors' branches. This tracked README documents the stable retrieval path; generated reports are retained with their corresponding run instead.
