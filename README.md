# PocketLM

PocketLM is a tiny, CPU-only language model designed for phones and other constrained devices. It uses a **budgeted suffix-backoff** idea: store a compact set of observed next-token counts for short-to-long contexts, then smoothly blend the longest matching context with its shorter fallbacks. Rare long contexts therefore do not become overconfident, while the context budget caps model size.

The reference implementation uses only Python's standard library. It trains and runs on x86-64 and ARM64, needs no GPU, native extensions, network access, or model downloads, and can be used from Android Python environments such as Termux. This is a small experimental word-level model, not a replacement for a general-purpose assistant.

## Quick start

```sh
python -m pocketlm train --out models/pocketlm.json.gz
python -m pocketlm sample --model models/pocketlm.json.gz --prompt "a small language model" --tokens 40
python -m pocketlm evaluate --model models/pocketlm.json.gz
```

Use your own UTF-8 text file as training data:

```sh
python -m pocketlm train --text my-notes.txt --out pocketlm.json.gz --max-order 5 --context-budget 12000
```

The bundled demonstration corpus is deliberately small and checked in at `data/demo.txt`; the default evaluator uses the separate fixed holdout `data/validation.txt` rather than reporting training-set perplexity. Evaluation reports the out-of-vocabulary token count and scores perplexity only on known target tokens (unknown words still enter the context as `<unk>`). Inference supports deterministic `--seed`, `--temperature`, and a bounded `--tokens` count. Models are gzip-compressed JSON, making them inspectable and portable.

## Design

- **Phone-friendly runtime:** pure Python, CPU-only, no third-party packages.
- **Bounded memory:** `--context-budget` limits the number of retained context states; each state keeps at most 32 next-token edges.
- **Adaptive backoff:** empirical next-token probabilities are blended from unigram through longest available suffix. A context with little evidence defers more to its shorter suffix.
- **Portable model:** gzip JSON contains the tokenizer vocabulary, counts, and model settings.
- **Deterministic experiments:** seeded sampling, a bundled corpus, unit tests, and a small validation report.

This baseline intentionally favors portability and reproducibility over neural-model fluency. The next useful research step is measuring quality/size tradeoffs on a larger licensed corpus and comparing this backoff model with a quantized recurrent model on actual phones.

## Test and benchmark

```sh
python -m unittest discover -v
python -m pocketlm train --out /tmp/pocketlm.json.gz
python -m pocketlm evaluate --model /tmp/pocketlm.json.gz
python -m pocketlm sample --model /tmp/pocketlm.json.gz --prompt "phones can" --tokens 24 --seed 7
```

The GitHub Actions workflow runs the same bounded smoke test in parallel on Ubuntu 24.04 ARM, Ubuntu 22.04 ARM, and Windows 11 ARM. Each matrix job has a **hard 10-minute timeout**. Runner identity, test/benchmark output, and JSON metrics are uploaded as a per-platform artifact on every run; normal Actions logs are also retained in the repository's Actions run page. See `ci-logs/README.md` for retrieval instructions. Apple Silicon macOS was initially attempted but its runner remained queued for 15 minutes without a host, so it is excluded rather than making CI wait on an unavailable runner.

## Limits and responsible use

The bundled corpus is synthetic demonstration prose and is not evidence of broad language ability. The model may repeat or produce incoherent text. Do not train on private text if the resulting model will be shared, and make sure you have rights to any added training data.
