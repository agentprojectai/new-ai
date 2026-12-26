#!/usr/bin/env python3
"""Cross-validate champion genomes on fresh synthetic-fitness seeds.

This is an evolution-fitness check, not a benchmark claim. It reports
both optimizers and preserves the per-seed values so fragile crowns are
visible instead of being hidden by a mean.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evo.fitness import evaluate_fitness, fitness_scalar  # noqa: E402
from evo.genome import Genome, GraphModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("champions", nargs="+")
    ap.add_argument("--steps", type=int, default=110)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--seed-base", type=int, default=777001)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.set_num_threads(2)
    results = []

    def checkpoint():
        if not args.out:
            return
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"steps": args.steps, "seeds": args.seeds,
                       "seed_base": args.seed_base, "results": results},
                      f, indent=2)

    for path in args.champions:
        name = os.path.basename(os.path.dirname(path)) + "/" + os.path.basename(path)
        try:
            genome = Genome.from_dict(json.load(open(path)))
            row = {"path": path, "optimizers": {}}
            for optimizer in ("muon", "adamw"):
                fits, accs = [], []
                for i in range(args.seeds):
                    seed = args.seed_base + i
                    result = evaluate_fitness(
                        GraphModel(genome), seed=seed, steps=args.steps,
                        B=8, T=32, optimizer=optimizer)
                    fits.append(fitness_scalar(result))
                    accs.append(result["recall_acc"])
                row["optimizers"][optimizer] = {
                    "mean": round(statistics.mean(fits), 4),
                    "std": round(statistics.pstdev(fits), 4),
                    "min": round(min(fits), 4),
                    "fits": [round(x, 4) for x in fits],
                    "acc_mean": round(statistics.mean(accs), 4),
                }
            results.append(row)
            checkpoint()
            m = row["optimizers"]["muon"]
            a = row["optimizers"]["adamw"]
            print(f"{name}: muon={m['mean']:.2f}±{m['std']:.2f} "
                  f"min={m['min']:.2f} acc={m['acc_mean']:.3f} | "
                  f"adamw={a['mean']:.2f}±{a['std']:.2f} "
                  f"min={a['min']:.2f} acc={a['acc_mean']:.3f}", flush=True)
        except Exception as e:
            print(f"{name}: ERROR {type(e).__name__}: {e}", flush=True)
            results.append({"path": path, "error": str(e)})
            checkpoint()
    if args.out:
        checkpoint()
        print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
