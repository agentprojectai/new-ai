# Data

TinyStories (roneneldan/TinyStories) — fetched by `python -m slm.data --dir data`
(train first 90 MB, valid 16 MB) wherever egress to huggingface.co is available.
CI runners fetch it fresh and cache it (key `tinydata-90mb-v1`); all benchmark
numbers in this repo come from those CI runs.

Do NOT train on a local copy whose train/valid files are byte-identical or
under ~9 MB — that indicates a failed download (fetch_capped reuses any
existing non-empty file). A local fetch was once corrupted exactly that way
(word-salad, train==valid) and silently produced a bogus 2.04 ppl model.
