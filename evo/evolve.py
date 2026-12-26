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


SCREEN_SEED = 4242   # fixed screening batches: fair comparison


def eval_organism(genome: Genome, steps: int, seed: int = SCREEN_SEED,
                  cull_log: list | None = None,
                  task_T: int = 48, optimizer: str = "muon") -> Organism | None:
    cull_log = [] if cull_log is None else cull_log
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
        model.reset_state(1)          # purge any probe-resident tensors
        ok, why = survives(prof)
        if not ok:
            cull_log.append(f"HARDWARE CULL: {why}")
            return None
        f = evaluate_fitness(model, seed=seed, steps=steps, T=task_T,
                             optimizer=optimizer)
        return Organism(genome=genome, fitness=fitness_scalar(f),
                        fdict=f, pdict=prof)
    except Exception as e:
        cull_log.append(f"eval crash (culled): {type(e).__name__}: "
                        f"{str(e)[:60]}")
        return None


def _write_metrics(outdir, island, gens_done, archive, cull_log, wall_min):
    if not archive.cells:
        m = {"island": island, "status": "empty", "gens_done": gens_done}
    else:
        champ = max(archive.cells.values(), key=lambda o: o.fitness)
        m = {"island": island, "status": "ok", "gens_done": gens_done,
             "cells": len(archive.cells), "wall_min": round(wall_min, 1),
             "best_fitness": round(champ.fitness, 4),
             "best_acc": round(champ.fdict["recall_acc"], 4),
             "culls": len(cull_log),
             "champion_params": champ.pdict.get("params")}
    json.dump(m, open(os.path.join(outdir, "metrics.json"), "w"), indent=1)


def run_island(island: int, gens: int, pop: int, steps: int,
               outdir: str, max_minutes: float = 55.0,
               init_genomes: list[Genome] | None = None,
               task_T: int = 48, optimizer: str = "muon",
               seed_base: int = 1000):
    os.makedirs(outdir, exist_ok=True)
    rng = random.Random(seed_base + island)
    torch.set_num_threads(min(4, os.cpu_count() or 2))
    V = task_vocab()
    archive = MapElites()
    cull_log: list[str] = []
    stats_rows = []
    t_start = time.time()

    # --- generation 0: seeds ---
    seeds = list(init_genomes or [])
    seed_target = len(seeds) + max(2, pop // 3)
    while len(seeds) < seed_target:
        g = Genome(width=rng.choice([12, 16, 24, 32, 48]),
                   vocab=V).seed(ctx_rank=rng.choice([4, 8, 16]))
        # multi-state seeds: r12's best champion EVOLVED a second state
        # buffer — cover that niche from gen 0 instead of hoping a
        # mutation finds it
        if rng.random() < 0.45:
            g.m_add_state(rng)
            if g.validate():
                g = Genome(width=g.width, vocab=V).seed(
                    ctx_rank=rng.choice([4, 8, 16]))
        seeds.append(g)
    print(f"[island {island}] gen0: evaluating {len(seeds)} seeds", flush=True)
    for g in seeds:
        try:
            org = eval_organism(g, steps, SCREEN_SEED, cull_log, task_T,
                              optimizer)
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
                if parent is None or rng.random() < 0.15:
                    child = Genome(width=rng.choice([12, 16, 24, 32, 48, 96]),
                                   vocab=V).seed(ctx_rank=rng.choice([4, 8, 16]))
                else:
                    child = parent.mutate(rng)
                    if child is None:
                        cull_log.append("mutation produced invalid genome")
                        continue
                org = eval_organism(child, steps, SCREEN_SEED, cull_log, task_T,
                              optimizer)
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
        with open(os.path.join(outdir, "cull_log.txt"), "w") as f:
            f.write("\n".join(cull_log[-400:]))
        _write_metrics(outdir, island, gen + 1, archive, cull_log,
                       (time.time() - t_start) / 60)

    if not archive.cells:
        print(f"[island {island}] EMPTY archive", flush=True)
        return None
    champ = max(archive.cells.values(), key=lambda o: o.fitness)
    # multi-seed re-score: same-genome fitness noise measured at 1.9-10.4x
    # across seeds, so screening fitness alone is not trustworthy
    rescored = []
    for s in range(3):
        m2 = GraphModel(champ.genome)
        f2 = evaluate_fitness(m2, seed=90210 + s, steps=steps * 2,
                                  T=task_T, optimizer=optimizer)
        rescored.append(fitness_scalar(f2))
    rescore_mean = sum(rescored) / len(rescored)
    print(f"[island {island}] champion re-score (3 fresh seeds x "
          f"{steps*2} steps): mean={rescore_mean:.3f} "
          f"fits={[round(x, 2) for x in rescored]}", flush=True)
    try:
        mm = json.load(open(os.path.join(outdir, "metrics.json")))
    except Exception:
        mm = {"island": island}
    mm["champion_rescore_mean"] = round(rescore_mean, 4)
    mm["task_T"] = task_T
    mm["champion_rescore_fits"] = [round(x, 4) for x in rescored]
    json.dump(mm, open(os.path.join(outdir, "metrics.json"), "w"), indent=1)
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
        raise SystemExit("no island archives found — merge inputs are "
                         "missing; check artifact names/pattern")
    # screening fitness is noisy (measured 1.9-10.4x across seeds): take
    # the top-K screen candidates and crown by multi-seed re-score mean.
    cands = []
    for fp in files:
        data = json.load(open(fp))
        for key, cell in data.get("cells", {}).items():
            cands.append((cell["fitness"], cell["genome"], fp, key))
    if not cands:
        raise SystemExit("no cells in island archives")
    cands.sort(key=lambda c: -c[0])
    shortlist = cands[:8]
    rescored = []
    for fit, gdict, fp, key in shortlist:
        g2 = Genome.from_dict(gdict)
        fits = []
        for s in range(3):
            m2 = GraphModel(g2)
            f2 = evaluate_fitness(m2, seed=90210 + s, steps=120)
            fits.append(fitness_scalar(f2))
        mean = sum(fits) / len(fits)
        rescored.append((mean, fit, gdict, fp, key, fits))
        print(f"  candidate {fp.split('/')[-2]} cell {key}: "
              f"screen={fit:.3f} rescore={mean:.3f} "
              f"fits={[round(x, 2) for x in fits]}", flush=True)
    mean, fit, gdict, src, key, fits = max(rescored, key=lambda c: c[0])
    print(f"crowned by RESCORE mean {mean:.3f} (screen {fit:.3f})")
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
    fits = []
    for s in range(3):
        m2 = GraphModel(g)
        f = evaluate_fitness(m2, seed=12345 + s, steps=60)
        fits.append(fitness_scalar(f))
        print(f"fresh-init fitness (seed {12345+s}): "
              f"{fitness_scalar(f):.3f}", flush=True)
    # cross-validation on a DIFFERENT seed set (crown candidates have
    # shown +-7.5 variance across seed sets; pool numbers can be fragile)
    xval = []
    for s in range(4):
        m3 = GraphModel(g)
        f3 = evaluate_fitness(m3, seed=777001 + s, steps=110)
        xval.append(fitness_scalar(f3))
    xval_mean = sum(xval) / len(xval)
    # worst-case matters: a champion that sometimes collapses to ~0
    # wastes GPU time. robust = decent mean AND no catastrophic seed.
    robust = bool(xval_mean > 0.5 * max(1e-9, mean)
                  and min(xval) > 0.15 * max(1e-9, mean))
    print(f"CROSS-VALIDATION (fresh seeds 777001-4, 110 steps): "
          f"mean={xval_mean:.3f} fits={[round(x,2) for x in xval]} -> "
          f"{'ROBUST' if robust else 'FRAGILE'}", flush=True)
    json.dump({"champion": g.to_dict(), "island_fitness": fit,
               "crossval_mean": round(xval_mean, 4),
               "crossval_fits": [round(x, 4) for x in xval],
               "robust": robust,
               "crown_rescore_mean": round(mean, 4),
               "crown_rescore_fits": [round(x, 4) for x in fits],
               "crown_source": src, "crown_cell": key,
               "profile": prof, "rescore_fits": fits,
               "rescore_mean": sum(fits) / len(fits)},
              open(os.path.join(outdir, "champion_summary.json"), "w"),
              indent=1)
    json.dump({"global_champion_fitness": fit,
               "rescore_mean": round(sum(fits) / len(fits), 4),
               "profile": {k: (round(v, 4) if isinstance(v, float) else v)
                           for k, v in prof.items()}},
              open(os.path.join(outdir, "metrics.json"), "w"), indent=1)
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
    ap.add_argument("--seed-base", type=int, default=1000,
                    help="RNG base per island — vary between rounds for "
                         "genuine novelty (fixed base replays the same "
                         "evolution)")
    ap.add_argument("--optimizer", default="muon",
                    choices=["muon", "adamw"],
                    help="fitness optimizer (muon: verified ~1.8x "
                         "iteration speedup, same champion quality)")
    ap.add_argument("--task-T", type=int, default=48,
                    help="sequence length for fitness tasks (longer = "
                         "more memory interference)")
    ap.add_argument("--seed-json", default="",
                    help="comma-separated URLs of champion genome jsons "
                         "to warm-start this island with")
    args = ap.parse_args()
    if args.merge:
        merge_islands(args.merge, args.out or "evo_runs/champion")
        return
    outdir = args.out or f"evo_runs/island_{args.island}"
    init_genomes = []
    if args.seed_json:
        import subprocess as sp
        for url in [u for u in args.seed_json.split(",") if u]:
            try:
                tmp = os.path.join(outdir, f"seed_{len(init_genomes)}.json")
                os.makedirs(outdir, exist_ok=True)
                if os.path.exists(url):          # local path (testing)
                    tmp = url
                else:
                    r = sp.run(["curl", "-sfL", url, "-o", tmp])
                    if r.returncode != 0:
                        print(f"seed fetch failed {url}", flush=True)
                        continue
                init_genomes.append(Genome.from_dict(json.load(open(tmp))))
            except Exception as e:
                print(f"seed fetch failed {url}: {e}", flush=True)
        print(f"[island {args.island}] warm-started with "
              f"{len(init_genomes)} champions", flush=True)
    run_island(args.island, args.gens, args.pop, args.steps, outdir,
               max_minutes=args.max_minutes, init_genomes=init_genomes,
               task_T=args.task_T, optimizer=args.optimizer,
               seed_base=args.seed_base)


if __name__ == "__main__":
    main()
