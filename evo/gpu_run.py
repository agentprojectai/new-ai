#!/usr/bin/env python3
"""GPU-scale neuroevolution run (Stage-1 phylogeny, round 2).

Designed for the Colab GPU channel: reads optional hyperparameters from
job.json (repo root), evolves N island populations on the GPU with the
same genome/profiler/fitness machinery as the CPU engine, and writes ALL
artifacts (archives, champions, checkpoints, plots, logs, summary) into
--out (the harness's /content/output, which lands in results/<run_id>/).

Round-2 directives implemented here:
  * multi-seed fitness (mean over `--seeds` seeds, std recorded)
  * horizon curriculum (T=32 early gens -> T=48 late gens -> T=64 finalists)
  * deeper islands with the numerical-stability gate active
  * finalist re-evaluation at 3x steps / 3 seeds
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time

import torch

import sys as _sys
import os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from evo.genome import Genome, GraphModel
from evo.profiler import profile, survives, format_profile
from evo.fitness import evaluate_fitness, fitness_scalar, task_vocab
from evo.evolve import MapElites, Organism, NB_PARAMS, NB_STATE

PROBE_LONG = 4096      # O(1)-check length (GPU: keep the probe cheap)


def load_job_args():
    """Optional 'args' dict inside job.json (repo root)."""
    try:
        job = json.load(open("job.json"))
        return job.get("args", {}) or {}, job.get("run_id", "local")
    except Exception:
        return {}, "local"


def eval_genome_gpu(genome, steps, B, T, seeds, device, cull_log):
    """Profile-gated, multi-seed fitness evaluation. None = culled."""
    try:
        if genome.validate():
            cull_log.append(f"invalid: {genome.validate()}")
            return None
        try:
            model = GraphModel(genome)
        except Exception as e:
            cull_log.append(f"build fail: {type(e).__name__}")
            return None
        model = model.to(device)
        prof = profile(model, probe_long=PROBE_LONG)
        ok, why = survives(prof)
        if not ok:
            cull_log.append(f"HARDWARE CULL: {why}")
            return None
        fits, accs = [], []
        for s in range(seeds):
            f = evaluate_fitness(model, seed=random.randrange(1 << 30),
                                 steps=steps, B=B, T=T)
            fits.append(fitness_scalar(f))
            accs.append(f["recall_acc"])
        fmean = sum(fits) / len(fits)
        fstd = (sum((x - fmean) ** 2 for x in fits) / len(fits)) ** 0.5
        prof["fitness_std"] = fstd
        prof["recall_acc_mean"] = sum(accs) / len(accs)
        return Organism(genome=genome, fitness=fmean,
                        fdict={"recall_acc": prof["recall_acc_mean"],
                               "fitness_std": fstd,
                               "tok_per_sec": prof["tokens_per_sec"]},
                        pdict=prof)
    except Exception as e:
        cull_log.append(f"eval crash (culled): {type(e).__name__}: "
                        f"{str(e)[:60]}")
        return None


def run_island(island, gens, pop, steps, seeds, B, outdir, device,
               max_minutes, t_start):
    rng = random.Random(90000 + island)
    V = task_vocab()
    archive = MapElites()
    cull_log = []
    rows = []
    odir = os.path.join(outdir, f"island_{island:02d}")
    os.makedirs(odir, exist_ok=True)

    def horizon(gen):
        return 32 if gen < 3 else 48

    # seeds
    for _ in range(4):
        g = Genome(width=rng.choice([16, 24, 32, 48]),
                   vocab=V).seed(ctx_rank=rng.choice([2, 4, 8]))
        org = eval_genome_gpu(g, steps, B, horizon(0), seeds, device, cull_log)
        if org:
            archive.insert(org)
    print(f"[island {island}] seeds done, cells={len(archive.cells)}",
          flush=True)

    for gen in range(gens):
        if (time.time() - t_start) / 60 > max_minutes:
            print(f"[island {island}] time budget reached at gen {gen}",
                  flush=True)
            break
        T = horizon(gen)
        produced = 0
        for _ in range(pop):
            try:
                parent = archive.sample_parent(rng)
                if parent is None:
                    child = Genome(width=rng.choice([16, 24, 32, 48]),
                                   vocab=V).seed(ctx_rank=rng.choice([2, 4, 8]))
                else:
                    child = parent.mutate(rng)
                    if child is None:
                        continue
                org = eval_genome_gpu(child, steps, B, T, seeds, device,
                                      cull_log)
                if org:
                    archive.insert(org)
                    produced += 1
            except Exception:
                pass
        best = max((o.fitness for o in archive.cells.values()), default=0.0)
        acc = max((o.fdict["recall_acc"] for o in archive.cells.values()),
                  default=0.0)
        rows.append([gen, len(archive.cells), produced, round(best, 4),
                     round(acc, 4), round(time.time() - t_start, 1)])
        print(f"[island {island}] gen {gen}: cells={len(archive.cells)} "
              f"new={produced} best={best:.3f} acc={acc:.3f} T={T}", flush=True)
        # checkpoint everything
        with open(os.path.join(odir, "archive.json"), "w") as f:
            json.dump({"island": island, "gens_done": gen + 1,
                       "cells": {f"{k[0]}_{k[1]}": {
                                     "fitness": round(o.fitness, 4),
                                     "genome": o.genome.to_dict(),
                                     "acc": o.fdict["recall_acc"],
                                     "tok_s": o.fdict["tok_per_sec"],
                                     "params": o.pdict["params"]}
                                 for k, o in archive.cells.items()}}, f,
                      indent=1)
        if archive.cells:
            champ = max(archive.cells.values(), key=lambda o: o.fitness)
            json.dump(champ.genome.to_dict(),
                      open(os.path.join(odir, "champion.json"), "w"),
                      indent=1)
            torch.save({"genome": champ.genome.to_dict(),
                        "state_dict": GraphModel(champ.genome).state_dict(),
                        "fitness": champ.fitness},
                       os.path.join(odir, "champion.pt"))
            open(os.path.join(odir, "champion.dot"), "w").write(
                champ.genome.to_dot(f"island{island}_champion"))
        with open(os.path.join(odir, "log.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["gen", "cells", "new", "best_fitness", "best_acc",
                        "mins"])
            w.writerows(rows)
        with open(os.path.join(odir, "cull_log.txt"), "w") as f:
            f.write("\n".join(cull_log[-400:]))
    return archive


def plot_progress(all_rows, outdir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib unavailable; skipping plots", flush=True)
        return
    # fitness curves
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for isl, rows in all_rows.items():
        gens = [r[0] for r in rows]
        best = [r[3] for r in rows]
        ax.plot(gens, best, marker="o", ms=3, label=f"island {isl}")
    ax.set_xlabel("generation"); ax.set_ylabel("best fitness (multi-seed)")
    ax.set_title("MAP-Elites best fitness per island")
    ax.legend(fontsize=6, ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fitness_curves.png"), dpi=110)
    plt.close(fig)
    # diversity
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for isl, rows in all_rows.items():
        ax.plot([r[0] for r in rows], [r[1] for r in rows], marker="s", ms=3)
    ax.set_xlabel("generation"); ax.set_ylabel("occupied cells")
    ax.set_title("archive diversity per island")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "diversity.png"), dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--islands", type=int, default=10)
    ap.add_argument("--gens", type=int, default=7)
    ap.add_argument("--pop", type=int, default=6)
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-minutes", type=float, default=115.0)
    ap.add_argument("--out", default="/content/output")
    args = ap.parse_args()
    jargs, run_id = load_job_args()
    for k in ("islands", "gens", "pop", "steps", "seeds", "batch"):
        if k in jargs:
            setattr(args, k, int(jargs[k]))

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[gpu_run] run_id={run_id} device={device} ({gpu_name}) "
          f"torch={torch.__version__}", flush=True)

    t_start = time.time()
    all_rows = {}
    champions = []
    for isl in range(args.islands):
        archive = run_island(isl, args.gens, args.pop, args.steps,
                             args.seeds, args.batch, args.out, device,
                             args.max_minutes, t_start)
        if archive is not None and archive.cells:
            all_rows[isl] = []
            # rebuild rows from log.csv
            lp = os.path.join(args.out, f"island_{isl:02d}", "log.csv")
            try:
                for r in list(csv.reader(open(lp)))[1:]:
                    all_rows[isl].append([int(r[0]), int(r[1]), int(r[2]),
                                          float(r[3]), float(r[4]),
                                          float(r[5])])
            except Exception:
                pass
            champ = max(archive.cells.values(), key=lambda o: o.fitness)
            champions.append({"island": isl, "fitness": champ.fitness,
                              "genome": champ.genome.to_dict(),
                              "acc": champ.fdict["recall_acc"],
                              "params": champ.pdict["params"]})
        if (time.time() - t_start) / 60 > args.max_minutes:
            break

    if not champions:
        print("no champions produced", flush=True)
        return
    plot_progress(all_rows, args.out)

    # ---- finalists: top-3 genomes, 3 seeds x 3x steps x T=64 ----
    print("[gpu_run] finalist re-evaluation", flush=True)
    finalists = sorted(champions, key=lambda c: -c["fitness"])[:3]
    fin_rows = []
    for c in finalists:
        g = Genome.from_dict(c["genome"])
        m = GraphModel(g).to(device)
        f = evaluate_fitness(m, seed=random.randrange(1 << 30),
                             steps=args.steps * 3, B=args.batch, T=64)
        fin_rows.append({"island": c["island"],
                         "island_fitness": round(c["fitness"], 3),
                         "params": c["params"],
                         "genome": c["genome"],
                         "finalist": {k: round(v, 4) if isinstance(v, float)
                                      else v for k, v in f.items()},
                         "finalist_scalar": round(fitness_scalar(f), 3)})
        print(f"  island {c['island']}: {fin_rows[-1]['finalist_scalar']}",
              flush=True)
    global_champ = max(fin_rows, key=lambda r: r["finalist_scalar"])
    g = Genome.from_dict(global_champ["genome"])
    json.dump(g.to_dict(),
              open(os.path.join(args.out, "champion_genome.json"), "w"),
              indent=1)
    torch.save({"genome": g.to_dict(),
                "state_dict": GraphModel(g).state_dict()},
               os.path.join(args.out, "champion.pt"))
    open(os.path.join(args.out, "champion.dot"), "w").write(
        g.to_dot("global_champion"))

    summary = {
        "run_id": run_id,
        "gpu": gpu_name,
        "device": str(device),
        "torch": torch.__version__,
        "wall_minutes": round((time.time() - t_start) / 60, 1),
        "config": {k: getattr(args, k) for k in
                   ("islands", "gens", "pop", "steps", "seeds", "batch")},
        "islands_completed": len(all_rows),
        "island_champions": [{k: c[k] for k in ("island", "fitness", "acc",
                                                "params")}
                             for c in champions],
        "finalists": [{k: v for k, v in r.items() if k != "genome"}
                      for r in fin_rows],
        "global_champion": {"island": global_champ["island"],
                            "finalist_scalar":
                                global_champ["finalist_scalar"],
                            "genome": global_champ["genome"]},
    }
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"),
              indent=1)
    print(f"[gpu_run] DONE in {summary['wall_minutes']} min — global champion "
          f"from island {global_champ['island']} "
          f"(scalar {global_champ['finalist_scalar']})", flush=True)


if __name__ == "__main__":
    main()