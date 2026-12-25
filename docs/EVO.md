# EVO — Bottom-Up Neuroevolution of a Sub-1B, KV-Cache-Free Architecture

The second research program in this repository (parallel to WEFT): the
architecture is NOT designed — it is **discovered by evolution** inside
hard hardware limits, then trained.

## Design principles

1. **Evolution over hand design.** A genome is an arbitrary directed graph
   of primitive tensor ops. Mutations act on the graph, not on a template:
   add/drop node, mutate op, rewire edges, mutate state decay, internal
   loop counts, and width. Nothing in the code knows what an "attention
   head" or an "SSM layer" is; the primitives are 10 generic operations:
   `lin, gate, outer_write, outer_read, decay, norm, conv, nonlin, add, mul`.
2. **O(1) memory by construction.** Within a decoding step the induced
   graph is acyclic (enforced by genome validation). Cross-token memory
   exists ONLY through fixed-size persistent state buffers
   (`{name: [slots, width]}`), written by `outer_write`/`decay` and read by
   `outer_read`. There is no KV cache and no growing history; the
   profiler *verifies* flat memory empirically by streaming 16k tokens
   through the loss path and measuring peak-RSS growth (< 24 MB allowed).
3. **Hardware gate before training.** Every organism is instantiated and
   profiled (4-bit weight projection + FP32 state + runtime overhead, real
   tokens/sec on a streaming pass). Anything projected above **800 MB**
   peak RAM, above 1B params, scaling with sequence length, or below
   200 tok/s is culled without spending a training step.
4. **Innate-learning-speed fitness.** Survivors are trained from random
   init for a small fixed budget on four synthetic algorithmic families —
   variable overwrite recall, nested-scope tracking, state-machine
   execution, rolling-buffer code diffs — and scored on validation-loss
   slope (how fast they learn) plus end-of-sequence long-range recall and
   a speed tiebreak. These synthetic tasks shape the *search for inductive
   bias* only; external benchmark evaluation of champions is separate.
5. **MAP-Elites diversity.** The archive grid is (params log-bucket ×
   state-ratio bucket), preventing premature convergence to one body plan;
   20 island populations evolve concurrently on free ARM64 CI and are
   merged into a global champion.

## Files

| file | role |
|---|---|
| `evo/genome.py` | graph genome (validation, 6 mutation operators, JSON/dot export) + streaming executor (`GraphModel`: `forward_stream`, `forward_loss`) |
| `evo/profiler.py` | hardware profiler & culling gate (800 MB ceiling, O(1) check, tok/s) |
| `evo/fitness.py` | synthetic task generators + learning-speed fitness |
| `evo/evolve.py` | MAP-Elites loop, islands, checkpointing, champion export & merge |
| `.github/workflows/cpu-arm.yml` | `evo-islands`: 20 concurrent ARM64 island evolutions + global merge job (dispatch: `gh workflow run cpu-arm.yml -f gens=10 -f pop=10 -f steps=90`) |
| `evo_runs/` | per-island archives, champions (`champion.json` is a `Genome.from_dict`-loadable model definition), logs |

## Reproduce locally (2-core sandbox)

```bash
python3 -m evo.evolve --island 0 --gens 3 --pop 8 --steps 30 --max-minutes 4
# champion: evo_runs/island_0/champion.json (+ .dot graph, log.csv)
python3 -m evo.evolve --merge 'evo_runs/island_*/archive.json' --out evo_runs/champion
```

## Champion contract

`champion.json` → `Genome.from_dict(json)` → `GraphModel(g)`; training data
never touches the genome format (topology + hyperparameters only), so a
champion is a *blank-slate architecture* ready for Stage-2 (ontogeny)
training on real coding corpora.
