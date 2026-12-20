## weft.gguf — the weightless model in a standard GGUF container

**Direct download:** https://github.com/agentprojectai/new-ai/releases/download/v0.2.0/weft.gguf

- **architecture:** `weft` (`general.architecture = "weft"`)
- **contents:** interpolated-PPM count tensors (orders 1–5), unigram table,
  65,724-token vocabulary, training hyperparameters — the entire trained
  state of the Weightless Executable Field Theory machine (~25 s of CPU
  training on 24 MB of raw literature)
- **validated:** round-trip verified by `scripts/export_gguf.py --verify`
  and parsed by the official `gguf-py` reader (unigram sum = 6,815,336
  tokens, exact)
- **size:** 23,000,224 bytes container (the pickled runtime state alone is
  5.27 MB; GGUF's flat int64 records add container overhead)

### Using it

Stock llama.cpp / PocketPal refuse unknown architectures **by design** —
no fixed ggml graph executes induced programs. The on-device runtime port
(WEFT as a llama.cpp architecture → llama.rn → PocketPal) is specified in
[docs/POCKETPAL.md](https://github.com/agentprojectai/new-ai/blob/main/docs/POCKETPAL.md).
This release is **stage 1** of that plan: the model file itself, ready for
the runtime.

Reproduce the model from source:

```bash
python3 scripts/export_gguf.py --out weft.gguf --verify
```
