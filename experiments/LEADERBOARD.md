# LEADERBOARD — SLM waves on native ARM64 runners

Protocol: byte-level TinyStories (first 90 MB train / full valid), same seed/data/steps
for all ideas, 10-min Actions budget with internal 8.5-min-class deadline watchdog
(`--deadline-s 380` train + bench+score after). Control = `dense` (L=6, d=256,
ffn=768, SwiGLU, tied head, ~5.18M params, int8 export). Challenger param counts
must sit within +/-5% of control (enforced at train start).

Gates (from Turn-1 spec): V: val_ppl_q <= 0.99 x control | T: >= 35 tok/s decode
| R: peak RSS <= 400 MB | C: coherence (no 4-gram run >=6, distinct-2 >= 0.75,
sentences present) | N: novel mechanism.

All scores are AFTER export quantization (`val_ppl_q`) — C++ runner reproduces them.

## Wave 1 (pending)
Idea pool: dense (control), ternary (A1), ssm (A4 oscillatory), conv (A7 temporal
circulant), mtp (A10 multi-token heads).

## Wave history

| wave | idea | status | val_ppl_q | tok/s | RSS MB | params | verdict |
|------|------|--------|-----------|-------|--------|--------|---------|
| — | — | — | — | — | — | — | wave 1 pending |
