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

## Round-1 phylogeny results (20 concurrent ARM64 islands, 2026-12-18)

Workflow run 51757594005: 20 islands × 14 generations × 14 offspring ×
100 training steps, every organism hardware-gated before training.

**Global champion** (`evo_runs/champion/champion.json`, committed by CI):
an *associative-memory controller* — input → outer_write (λ=0.9) into a
2-slot, width-45 state → outer_read + residual skip → tanh → output head.
5,708 params, 8.7k tok/s streaming, O(1) memory verified (flat RSS to 16k
tokens), hardware gate PASS.

**Selection-pressure hardening discovered during the round** (all fixed
and permanent in the engine):
1. *Explosive-graph exploit* — a multiplicative outer-product loop with no
   normalization reached init loss 2.7e14 and was rewarded for "stabilizing
   from explosion". Fix: activation-magnitude probe in the profiler
   (cull > 1e4) + fitness clipping (loss_drop ≤ 5, explosive init ×0.01).
2. *Island fragility* — a single mutant crashing the whole island: full
   crash isolation (mutation/eval/insert paths), per-organism culls.
3. *MAP-Elites descriptor collapse* — params-bucket offset bug put every
   body in one row; fixed so the grid actually spans body sizes.

## Stage-2 (ontogeny) contract

A champion genome is locked and trainable: fresh-init training on the
synthetic mixture shows monotone loss descent (loss 3.0→1.9 with 3× steps
in the smoke). Stage-2 proper — training the locked graph on real
coding/tool-use corpora — is the next program phase.

## Round-2 directives (from round-1 post-mortem)

1. **Multi-seed fitness averaging** — round-1 fitness used one training
   seed; the champion's score varies 1.9–10.4 across seeds at 200 steps
   (single-seed selection noise). Round 2: fitness = mean over 3 seeds,
   finalists re-scored at 3× steps.
2. **Curriculum on horizon** — start T=32, expand to 64 for finalists;
   tiny graphs need shorter horizons to build state representations first.
3. **Deeper islands** — 20 islands × 20 generations with the stability
   gate, now that the fitness landscape is honest.
4. **Stage-2 (ontogeny)** — lock the round-2 champion graph and train on
   real coding/tool-use corpora (the champion contract already supports
   this: `Genome.from_dict` → `GraphModel`).

## GPU channel (Colab T4, round-2 dispatch)

The GPU channel runs any script committed to `main` via `job.json`
({run_id, gpu, script, requirements, output_dir}); artifacts written to
`/content/output` return as `results/<run_id>/`. Dispatched:
`evo-gpu-r2` — 10 islands × 7 gens × 6 offspring × 160 steps × 2 seeds,
B=32 on T4, horizon curriculum (32→48→64), finalist re-eval at 3× steps,
full artifact export (archives, champion.pt checkpoints, plots,
summary.json). Multi-seed fitness is the round-2 selection fix.
