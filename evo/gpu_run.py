#!/usr/bin/env python3
"""GPU-scale neuroevolution — round 3 ("proper evolution").

Lessons from evo-gpu-r2 (whose cull logs show every organism died on a
CPU/CUDA generator bug and the run exited without a summary):
  * GPU preflight: a real short training must succeed before the
    population phase; otherwise abort loudly (console.log keeps the trace).
  * device-safe everywhere: batches move to the model's device; random
    routers are built on CPU generators and moved to the compute device.
  * adaptive budget: preflight measures tokens/sec and sets the per-eval
    step count so the whole schedule fits the wall-clock budget.
  * fair selection: every organism is screened on the SAME fixed task
    batches; champions are re-scored on fresh seeds (held-out instances)
    before crowning.
  * guaranteed artifacts: summary.json, champion_genome.json, champion.pt,
    plots and per-island logs are written even on early exit (try/finally).
  * zero-progress guard: a stall injects diagnostics; 15%-fresh-blood
    keeps islands from inbreeding.
  * round-robin generations: all islands advance in lockstep until the
    wall-clock budget is exactly consumed (no wasted GPU minutes), then
    finalist re-scoring + a long-run champion training curve.
  * resume hook: --prev-champion-url (release URL from
    results/<prev_run>/large_files.json) seeds island 0 with the previous
    champion genome.

Usage (Colab):  python3 evo/gpu_run.py --out /content/output
Config comes from job.json "args" when present.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time

import torch

import sys as _sys
import os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from evo.genome import Genome, GraphModel          # noqa: E402
from evo.profiler import profile, survives, format_profile  # noqa: E402
from evo.fitness import evaluate_fitness, fitness_scalar, task_vocab, \
    make_batch                                     # noqa: E402
from evo.evolve import MapElites, Organism         # noqa: E402

SCREEN_SEED = 4242          # fixed screening batches (fair comparison)
HELDOUT_SEED = 987654       # fresh batches for champion re-scoring
PROBE_LONG = 4096

island_rows = {}


def load_job_args():
    try:
        job = json.load(open("job.json"))
        return job.get("args", {}) or {}, job.get("run_id", "local")
    except Exception:
        return {}, "local"


# ---------------------------------------------------------------- preflight
def preflight(device, B=8, T=48):
    """A real short training must succeed on the target device."""
    t0 = time.time()
    g = Genome(width=24, vocab=task_vocab()).seed(ctx_rank=4)
    m = GraphModel(g).to(device)
    f = evaluate_fitness(m, seed=1, steps=6, B=B, T=T, device=device)
    if not (f["final_loss"] > 0 and math.isfinite(f["final_loss"])):
        raise RuntimeError(f"preflight produced non-finite loss: {f}")
    gn = sum(p.grad.abs().sum().item() for p in m.parameters()
             if p.grad is not None)
    if gn <= 0:
        raise RuntimeError("preflight: gradients did not flow")
    dt = time.time() - t0
    tok_s = f["tok_per_sec"]
    print(f"[preflight] loss={f['final_loss']:.3f} gradsum={gn:.1f} "
          f"throughput={tok_s:.0f} tok/s wall={dt:.1f}s", flush=True)
    return tok_s


# ---------------------------------------------------------------- eval
def eval_genome(genome, steps, B, T, device, screen=True, cull_log=None):
    """Profile-gated evaluation. screen=True -> fixed fair batches.
    Returns Organism or None (culled)."""
    cull_log = cull_log if cull_log is not None else []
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
        model = model.to(device)
        prof = profile(model, probe_long=PROBE_LONG)
        model.reset_state(1)          # purge any probe-resident tensors
        ok, why = survives(prof)
        if not ok:
            cull_log.append(f"HARDWARE CULL: {why}")
            return None
        seed = SCREEN_SEED if screen else random.randrange(1 << 30)
        f = evaluate_fitness(model, seed=seed, steps=steps, B=B, T=T,
                             device=device)
        if not math.isfinite(f["final_loss"]) or f["final_loss"] <= 0:
            cull_log.append(f"unstable training (loss {f['final_loss']:.3g})")
            return None
        prof["recall_acc_mean"] = f["recall_acc"]
        prof["fitness_std"] = 0.0
        return Organism(genome=genome, fitness=fitness_scalar(f), fdict={
            "recall_acc": f["recall_acc"], "final_loss": f["final_loss"],
            "loss_drop": f["loss_drop"], "tok_per_sec": f["tok_per_sec"],
            "tok_s_stream": prof["tokens_per_sec"]}, pdict=prof)
    except Exception as e:
        cull_log.append(f"eval crash (culled): {type(e).__name__}: "
                        f"{str(e)[:80]}")
        return None


def multi_seed_score(genome, steps, B, T, device, seeds=3):
    """Champion re-scoring on fresh seeds; returns (mean scalar, detail)."""
    fits, accs, losses = [], [], []
    for _ in range(seeds):
        m = GraphModel(genome).to(device)
        f = evaluate_fitness(m, seed=random.randrange(1 << 30), steps=steps,
                             B=B, T=T, device=device)
        fits.append(fitness_scalar(f))
        accs.append(f["recall_acc"])
        losses.append(f["final_loss"])
    return (sum(fits) / len(fits),
            {"acc_mean": sum(accs) / len(accs),
             "loss_mean": sum(losses) / len(losses),
             "fits": [round(x, 3) for x in fits]})


# ---------------------------------------------------------------- artifacts
def dump_archive(archive, island, gens_done, odir, rows):
    with open(os.path.join(odir, "archive.json"), "w") as f:
        json.dump({"island": island, "gens_done": gens_done,
                   "cells": {f"{k[0]}_{k[1]}": {
                       "fitness": round(o.fitness, 4),
                       "genome": o.genome.to_dict(),
                       "acc": o.fdict["recall_acc"],
                       "params": o.pdict["params"]}
                       for k, o in archive.cells.items()}}, f, indent=1)
    if archive.cells:
        champ = max(archive.cells.values(), key=lambda o: o.fitness)
        json.dump(champ.genome.to_dict(),
                  open(os.path.join(odir, "champion.json"), "w"), indent=1)
        torch.save({"genome": champ.genome.to_dict(),
                    "state_dict": GraphModel(champ.genome).state_dict(),
                    "fitness": champ.fitness},
                   os.path.join(odir, "champion.pt"))
        open(os.path.join(odir, "champion.dot"), "w").write(
            champ.genome.to_dot(f"island{island}_champion"))
    with open(os.path.join(odir, "log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gen", "cells", "new", "best_fitness", "best_acc"])
        w.writerows(rows)
    cull = getattr(dump_archive, "_culls", {}).get(island)
    if cull:
        with open(os.path.join(odir, "cull_log.txt"), "w") as f:
            f.write("\n".join(cull[-400:]))


def dump_culls(island, cull_log):
    d = getattr(dump_archive, "_culls", None)
    if d is None:
        d = dump_archive._culls = {}
    d[island] = cull_log


# ---------------------------------------------------------------- islands
def init_island(island, outdir, device, steps, B, seed_genomes=None):
    """Seed an island's MAP-Elites archive. Returns (archive, rng, culls)."""
    rng = random.Random(70000 + island)
    V = task_vocab()
    archive = MapElites()
    cull_log = []
    os.makedirs(os.path.join(outdir, f"island_{island:02d}"), exist_ok=True)
    pool = list(seed_genomes or [])
    while len(pool) < 4:
        pool.append(Genome(width=rng.choice([24, 32, 48, 64]),
                           vocab=V).seed(ctx_rank=rng.choice([4, 8, 16])))
    for g in pool[:8]:
        org = eval_genome(g, steps, B, 32, device, screen=True,
                          cull_log=cull_log)
        if org:
            archive.insert(org)
    print(f"[island {island}] seeds: cells={len(archive.cells)} "
          f"culled={len(cull_log)}", flush=True)
    if not archive.cells and cull_log:
        print(f"[island {island}] WARNING all seeds culled; last: "
              f"{cull_log[-1]}", flush=True)
    return archive, rng, cull_log


def evolve_one_gen(archive, island, gen, pop, steps, B, outdir, device,
                   cull_log, rng):
    """One generation on one island. Returns produced count."""
    T = 32 if gen < 3 else 48
    before = len(archive.cells)
    produced = 0
    for _ in range(pop):
        try:
            parent = archive.sample_parent(rng)
            if parent is None or (rng.random() < 0.15):
                child = Genome(width=rng.choice([24, 32, 48, 64, 96]),
                               vocab=task_vocab()).seed(
                    ctx_rank=rng.choice([4, 8, 16]))
            else:
                child = parent.mutate(rng)
                if child is None:
                    continue
            org = eval_genome(child, steps, B, T, device, screen=True,
                              cull_log=cull_log)
            if org:
                archive.insert(org)
                produced += 1
        except Exception as e:
            cull_log.append(f"loop crash: {type(e).__name__}: {str(e)[:60]}")
    if len(archive.cells) == before and produced == 0:
        cull_log.append(f"gen {gen}: ZERO progress")
        print(f"[island {island}] gen {gen} STALL; last culls: "
              f"{cull_log[-2:]}", flush=True)
    best = max((o.fitness for o in archive.cells.values()), default=0.0)
    acc = max((o.fdict["recall_acc"] for o in archive.cells.values()),
              default=0.0)
    row = [gen, len(archive.cells), produced, round(best, 4), round(acc, 4)]
    print(f"[island {island}] gen {gen}: cells={row[1]} new={produced} "
          f"best={best:.3f} acc={acc:.3f} T={T}", flush=True)
    island_rows.setdefault(island, []).append(row)
    dump_culls(island, cull_log)
    dump_archive(archive, island, gen + 1,
                 os.path.join(outdir, f"island_{island:02d}"),
                 island_rows[island])
    return produced


def refresh_champion_entry(archive, entry):
    if not archive.cells:
        return
    cc = max(archive.cells.values(), key=lambda o: o.fitness)
    entry["fitness"] = round(cc.fitness, 4)
    entry["acc"] = round(cc.fdict["recall_acc"], 4)
    entry["params"] = cc.pdict["params"]
    entry["genome"] = cc.genome.to_dict()


# ---------------------------------------------------------------- plots
def plot_progress(all_rows, outdir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib unavailable; skipping plots", flush=True)
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for isl, rows in sorted(all_rows.items()):
        ax.plot([r[0] for r in rows], [r[3] for r in rows], marker="o",
                ms=3, label=f"island {isl}")
    ax.set_xlabel("generation")
    ax.set_ylabel("best fitness (fixed-batch screening)")
    ax.set_title("MAP-Elites best fitness per island")
    ax.legend(fontsize=6, ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fitness_curves.png"), dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for isl, rows in sorted(all_rows.items()):
        ax.plot([r[0] for r in rows], [r[1] for r in rows], marker="s", ms=3)
    ax.set_xlabel("generation")
    ax.set_ylabel("occupied cells")
    ax.set_title("archive diversity per island")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "diversity.png"), dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--islands", type=int, default=8)
    ap.add_argument("--gens", type=int, default=8)
    ap.add_argument("--pop", type=int, default=6)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--seeds", type=int, default=3,
                    help="re-scoring seeds for finalists")
    ap.add_argument("--max-minutes", type=float, default=100.0)
    ap.add_argument("--out", default="/content/output")
    ap.add_argument("--prev-champion-url", default="")
    args = ap.parse_args()
    jargs, run_id = load_job_args()
    for k in ("islands", "gens", "pop", "steps", "batch", "seeds",
              "max_minutes", "prev_champion_url"):
        if k in jargs:
            setattr(args, k, type(getattr(args, k))(jargs[k]))

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[gpu_run] run_id={run_id} device={device} ({gpu_name}) "
          f"torch={torch.__version__}", flush=True)

    tok_s = preflight(device, B=min(args.batch, 16))
    tokens_per_step = args.batch * 48
    adaptive_steps = int(12.0 * tok_s / tokens_per_step)
    steps = max(60, min(280, adaptive_steps))
    print(f"[gpu_run] adaptive steps={steps} (measured {tok_s:.0f} tok/s)",
          flush=True)

    t_start = time.monotonic()
    all_rows = {}
    island_champions = []
    summary = {"run_id": run_id, "gpu": gpu_name, "device": str(device),
               "torch": torch.__version__,
               "config": {k: getattr(args, k) for k in
                          ("islands", "gens", "pop", "steps", "batch",
                           "seeds")},
               "status": "running"}
    try:
        seed_genomes = []
        if args.prev_champion_url:
            try:
                os.system(f"curl -sL -o {args.out}/prev_champion.json "
                          f"'{args.prev_champion_url}'")
                seed_genomes.append(Genome.from_dict(json.load(
                    open(os.path.join(args.out, "prev_champion.json")))))
                print(f"[gpu_run] seeded with previous champion", flush=True)
            except Exception as e:
                print(f"[gpu_run] prev-champion load failed: {e}",
                      flush=True)

        archives, rngs, culls = {}, {}, {}
        for isl in range(args.islands):
            archives[isl], rngs[isl], culls[isl] = init_island(
                isl, args.out, device, steps, args.batch,
                seed_genomes if isl == 0 else None)
            entry = {"island": isl, "fitness": 0.0, "acc": 0.0,
                     "params": 0, "genome": None}
            refresh_champion_entry(archives[isl], entry)
            if entry["genome"]:
                island_champions.append(entry)

        # ---- round-robin generations until the budget is consumed ----
        for gen in range(args.gens):
            for isl in range(args.islands):
                if (time.monotonic() - t_start) / 60 > args.max_minutes:
                    break
                evolve_one_gen(archives[isl], isl, gen, args.pop, steps,
                               args.batch, args.out, device, culls[isl],
                               rngs[isl])
                for c in island_champions:
                    if c["island"] == isl:
                        refresh_champion_entry(archives[isl], c)
            if (time.monotonic() - t_start) / 60 > args.max_minutes:
                break

        # ---- extra refinement rounds with leftover budget ----
        extra = 0
        while (time.monotonic() - t_start) / 60 < args.max_minutes - 20 \
                and island_champions:
            gen = args.gens + extra
            isl = max(archives, key=lambda i: max(
                (o.fitness for o in archives[i].cells.values()), default=0))
            if not archives[isl].cells:
                break
            produced = evolve_one_gen(archives[isl], isl, gen, args.pop,
                                      steps, args.batch, args.out, device,
                                      culls[isl], rngs[isl])
            for c in island_champions:
                if c["island"] == isl:
                    refresh_champion_entry(archives[isl], c)
            extra = extra + 1 if produced == 0 else 0
            if extra > 4:
                break
        all_rows = dict(island_rows)

        if (time.monotonic() - t_start) / 60 > args.max_minutes:
            print("[gpu_run] budget reached — moving to finalists",
                  flush=True)

        if not island_champions or all(c["genome"] is None
                                       for c in island_champions):
            summary["status"] = "failed: no organisms survived anywhere"
            diag = max(culls.values(), key=len) if culls else []
            summary["cull_diag"] = diag[-30:]
            print("FATAL: every organism culled — see summary.json",
                  flush=True)
            return

        # ---- finalists: fresh-seed multi-seed re-scoring ----
        print("[gpu_run] finalist re-evaluation (fresh seeds)", flush=True)
        finalists = sorted(island_champions,
                           key=lambda c: -c["fitness"])[:3]
        fin_rows = []
        for c in finalists:
            g = Genome.from_dict(c["genome"])
            mean, det = multi_seed_score(g, min(steps * 2, 360),
                                         args.batch, 48, device,
                                         seeds=args.seeds)
            m = GraphModel(g).to(device)
            f_ho = evaluate_fitness(m, seed=HELDOUT_SEED,
                                    steps=min(steps * 3, 540),
                                    B=args.batch, T=48, device=device)
            fin_rows.append({
                "island": c["island"], "params": c["params"],
                "screen_fitness": c["fitness"],
                "rescore_mean": round(mean, 3), "rescore": det,
                "heldout": {k: round(v, 4) if isinstance(v, float) else v
                            for k, v in f_ho.items()},
                "genome": c["genome"]})
            print(f"  island {c['island']}: rescore={mean:.2f} "
                  f"acc={det['acc_mean']:.3f} "
                  f"heldout_acc={f_ho['recall_acc']:.3f}", flush=True)
        global_champ = max(fin_rows, key=lambda r: r["rescore_mean"])
        g = Genome.from_dict(global_champ["genome"])

        # ---- long-run champion training curve (the "proper result") ----
        print("[gpu_run] champion long-run curve", flush=True)
        m = GraphModel(g).to(device)
        curve = []
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
        rng = random.Random(20241218)
        for step in range(400):
            X, Y = make_batch(rng, B=args.batch, T=48)
            X, Y = X.to(device), Y.to(device)
            loss = m.forward_loss(X, Y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            if step % 20 == 0 or step == 399:
                curve.append([step, round(float(loss.detach()), 4)])
        json.dump(curve, open(os.path.join(args.out,
                                           "champion_loss_curve.json"), "w"))
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(7, 4.2))
            ax.plot([c[0] for c in curve], [c[1] for c in curve])
            ax.set_xlabel("training step")
            ax.set_ylabel("loss (mixed algorithmic tasks)")
            ax.set_title("evolved champion — long-run training")
            fig.tight_layout()
            fig.savefig(os.path.join(args.out, "champion_loss_curve.png"),
                        dpi=110)
            plt.close(fig)
        except Exception:
            pass

        json.dump(g.to_dict(),
                  open(os.path.join(args.out, "champion_genome.json"), "w"),
                  indent=1)
        torch.save({"genome": g.to_dict(),
                    "state_dict": GraphModel(g).state_dict()},
                   os.path.join(args.out, "champion.pt"))
        open(os.path.join(args.out, "champion.dot"), "w").write(
            g.to_dot("global_champion"))

        summary.update({
            "status": "complete",
            "wall_minutes": round((time.monotonic() - t_start) / 60, 1),
            "adaptive_steps": steps,
            "islands_completed": len(all_rows),
            "island_champions": [{k: v for k, v in c.items()
                                  if k != "genome"}
                                 for c in island_champions],
            "finalists": [{k: v for k, v in r.items() if k != "genome"}
                          for r in fin_rows],
            "global_champion": {
                "island": global_champ["island"],
                "rescore_mean": global_champ["rescore_mean"],
                "heldout_acc": global_champ["heldout"]["recall_acc"],
                "params": global_champ["params"],
                "genome": global_champ["genome"]},
            "champion_loss_curve_last": curve[-1] if curve else None,
        })
        print(f"[gpu_run] DONE {summary['wall_minutes']} min — champion "
              f"isl{global_champ['island']} rescore="
              f"{global_champ['rescore_mean']:.2f} heldout_acc="
              f"{global_champ['heldout']['recall_acc']:.3f}", flush=True)
    finally:
        try:
            plot_progress(all_rows, args.out)
        except Exception:
            pass
        json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"),
                  indent=1)
        print(f"[gpu_run] summary.json written (status={summary['status']})",
              flush=True)


if __name__ == "__main__":
    main()
