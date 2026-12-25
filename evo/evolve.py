"""Evolutionary loop: MAP-Elites over graph genomes.

Usage:
  python3 -m evo.evolve --island 3 --gens 8 --pop 12 --steps 90
  python3 -m evo.evolve --merge evo_runs/island_*/archive.json --out evo_runs/champion

Each island keeps its own MAP-Elites archive. Behavior descriptor:
(params log-bucket, state-to-param ratio bucket). Elites are selected by
fitness_scalar (learning speed + recall + speed tiebreak). Every organism
must pass the hardware gate (profiler.survives) BEFORE training; failures
are culled and counted.

Artifacts per island: archive.json (elites), champion.json/.dot (best
genome + graphviz), log.csv (generation stats).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import random
import time
from dataclasses import dataclass

import torch

from .genome import Genome, GraphModel
from .profiler import profile, survives, format_profile, RAM_CEILING_MB
from .fitness import evaluate_fitness, fitness_scalar, task_vocab

NB_PARAMS = 6      # log2(params) buckets
NB_STATE = 4       # state-ratio buckets


def descriptor(g: Genome) -> tuple[int, int]:
    from .genome import quantized_bytes
    m = GraphModel(g)
    w4, st, n = quantized_bytes(m)
    # log2 params relative to 256: 256->0, 512->1, 1k->2, 2k->3, 4k->4, 8k+->5
    p_bucket = min(NB_PARAMS - 1, max(0, int(math.log2(max(2, n))) - 8))
    ratio = st / max(1.0, w4)
    s_bucket = min(NB_STATE - 1, int(ratio * 4))
    return (p_bucket, s_bucket)


@dataclass
class Organism:
    genome: Genome
    fitness: float = -1e9
    fdict: dict | None = None
    pdict: dict | None = None


class MapElites:
    def __init__(self):
        self.cells: dict[tuple, Organism] = {}

    def insert(self, org: Organism):
        try:
            key = descriptor(org.genome)
        except Exception:
            key = (NB_PARAMS - 1, 0)
        cur = self.cells.get(key)
        if cur is None or org.fitness > cur.fitness:
            self.cells[key] = org

    def sample_parent(self, rng: random.Random) -> Genome | None:
        if not self.cells:
            return None
        return rng.choice(list(self.cells.values())).genome

    def dicts(self):
        out = {}
        for k, org in self.cells.items():
            out[f"{k[0]}_{k[1]}"] = {
                "fitness": round(org.fitness, 4),
                "genome": org.genome.to_dict(),
                "fdict": org.fdict,
                "pdict": {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                          for kk, vv in (org.pdict or {}).items()},
            }
        return out


def eval_organism(genome: Genome, steps: int, seed: int,
                  cull_log: list) -> Organism | None:
    try:
        err = genome.validate()
        if err:
            cull_log.append(f"invalid: {err}")
            return None
        try:
            model = GraphModel(genome)
        except Exception as e:
            cull_log.append(f"build fail: {type(e).__name__}")
            return None
        prof = profile(model)
        ok, why = survives(prof)
        if not ok:
            cull_log.append(f"HARDWARE CULL: {why}")
            return None
        f = evaluate_fitness(model, seed=seed, steps=steps)
        return Organism(genome=genome, fitness=fitness_scalar(f),
                        fdict=f, pdict=prof)
    except Exception as e:
        cull_log.append(f"eval crash (culled): {type(e).__name__}: "
                        f"{str(e)[:60]}")
        return None


def run_island(island: int, gens: int, pop: int, steps: int,
               outdir: str, max_minutes: float = 55.0,
               init_genomes: list[Genome] | None = None):
    os.makedirs(outdir, exist_ok=True)
    rng = random.Random(1000 + island)
    torch.set_num_threads(min(4, os.cpu_count() or 2))
    V = task_vocab()
    archive = MapElites()
    cull_log: list[str] = []
    stats_rows = []
    t_start = time.time()

    # --- generation 0: seeds ---
    seeds = init_genomes or []
    while len(seeds) < max(2, pop // 3):
        g = Genome(width=rng.choice([8, 12, 16, 24]),
                   vocab=V).seed(ctx_rank=rng.choice([2, 4, 6]))
        seeds.append(g)
    print(f"[island {island}] gen0: evaluating {len(seeds)} seeds", flush=True)
    for g in seeds:
        try:
            org = eval_organism(g, steps, rng.randrange(1 << 30), cull_log)
        except Exception as e:
            cull_log.append(f"seed crash: {type(e).__name__}")
            org = None
        if org:
            archive.insert(org)
            print(f"  seed fitness={org.fitness:.2f} "
                  f"({format_profile(org.pdict)})", flush=True)
        else:
            print(f"  seed culled: {cull_log[-1]}", flush=True)

    # --- generations ---
    for gen in range(gens):
        if (time.time() - t_start) / 60 > max_minutes:
            print(f"[island {island}] time budget reached at gen {gen}",
                  flush=True)
            break
        produced = 0
        for _ in range(pop):
            try:
                parent = archive.sample_parent(rng)
                if parent is None:
                    child = Genome(width=rng.choice([8, 16, 24]),
                                   vocab=V).seed(ctx_rank=rng.choice([2, 4, 6]))
                else:
                    child = parent.mutate(rng)
                    if child is None:
                        cull_log.append("mutation produced invalid genome")
                        continue
                org = eval_organism(child, steps, rng.randrange(1 << 30),
                                    cull_log)
                if org:
                    archive.insert(org)
                    produced += 1
            except Exception as e:
                cull_log.append(f"loop crash (skipped): {type(e).__name__}: "
                                f"{str(e)[:60]}")
        best = max((o.fitness for o in archive.cells.values()), default=0.0)
        stats_rows.append([gen, len(archive.cells), produced, round(best, 4),
                           round(time.time() - t_start, 1)])
        print(f"[island {island}] gen {gen}: cells={len(archive.cells)} "
              f"new={produced} best={best:.3f}", flush=True)
        # checkpoint
        champ = max(archive.cells.values(), key=lambda o: o.fitness)
        with open(os.path.join(outdir, "archive.json"), "w") as f:
            json.dump({"island": island, "gens_done": gen + 1,
                       "cells": archive.dicts()}, f, indent=1)
        with open(os.path.join(outdir, "champion.json"), "w") as f:
            json.dump(champ.genome.to_dict(), f, indent=1)
        with open(os.path.join(outdir, "champion.dot"), "w") as f:
            f.write(champ.genome.to_dot(f"island{island}_champion"))
        with open(os.path.join(outdir, "log.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["gen", "cells", "new", "best_fitness", "secs"])
            w.writerows(stats_rows)

    if not archive.cells:
        print(f"[island {island}] EMPTY archive", flush=True)
        return None
    champ = max(archive.cells.values(), key=lambda o: o.fitness)
    print(f"[island {island}] CHAMPION fitness={champ.fitness:.3f} "
          f"acc={champ.fdict['recall_acc']:.3f} "
          f"({format_profile(champ.pdict)})", flush=True)
    n_cull = sum(1 for c in cull_log if c.startswith("HARDWARE CULL"))
    print(f"[island {island}] hardware culls: {n_cull}/{len(cull_log)} "
          f"gate events", flush=True)
    return champ


def merge_islands(pattern: str, outdir: str):
    """Combine island archives; re-evaluate the global champion briefly."""
    import torch as _t
    files = sorted(glob.glob(pattern))
    if not files:
        print("no island archives found"); return None
    global_best = None
    for fp in files:
        data = json.load(open(fp))
        for key, cell in data.get("cells", {}).items():
            if global_best is None or cell["fitness"] > global_best[0]:
                global_best = (cell["fitness"], cell["genome"], fp, key)
    if not global_best:
        print("no cells in island archives"); return None
    fit, gdict, src, key = global_best
    g = Genome.from_dict(gdict)
    os.makedirs(outdir, exist_ok=True)
    json.dump(g.to_dict(), open(os.path.join(outdir, "champion.json"), "w"),
              indent=1)
    open(os.path.join(outdir, "champion.dot"), "w").write(
        g.to_dot("global_champion"))
    print(f"GLOBAL CHAMPION fitness={fit:.3f} from {src} cell {key}")
    print(g.to_dot())
    m = GraphModel(g)
    prof = profile(m)
    print("profile:", format_profile(prof))
    ok, why = survives(prof)
    print("hardware gate:", "PASS" if ok else f"FAIL ({why})")
    f = evaluate_fitness(m, seed=12345, steps=60)
    print("fresh-init fitness check:",
          {k: round(v, 3) if isinstance(v, float) else v for k, v in f.items()},
          "scalar:", round(fitness_scalar(f), 3))
    json.dump({"champion": g.to_dict(), "island_fitness": fit,
               "profile": prof, "fresh_fitness": f},
              open(os.path.join(outdir, "champion_summary.json"), "w"), indent=1)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--island", type=int, default=0)
    ap.add_argument("--gens", type=int, default=8)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--steps", type=int, default=90)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-minutes", type=float, default=55.0)
    ap.add_argument("--merge", default=None,
                    help="glob of island archives to merge")
    args = ap.parse_args()
    if args.merge:
        merge_islands(args.merge, args.out or "evo_runs/champion")
        return
    outdir = args.out or f"evo_runs/island_{args.island}"
    run_island(args.island, args.gens, args.pop, args.steps, outdir,
               max_minutes=args.max_minutes)


if __name__ == "__main__":
    main()
