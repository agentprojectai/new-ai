#!/usr/bin/env python3
"""Stage 2 — ontogeny: lock the evolved graph, train it on real text.

Takes a Stage-1 champion genome (evolved purely for algorithmic
inductive bias on synthetic tasks), re-targets it to a byte-level
tokenizer (only embed/head resize — the evolved graph, its ops and
fixed-size state tensors are kept exactly as evolved), and trains from
scratch on real public code fetched inside the run. No benchmark
evaluation text ever enters training.

Hardware discipline is inherited from the evolved design: the executor
streams with fixed-size state tensors (zero KV cache), so peak memory
is O(1) in sequence length. A long-context probe must PASS before
training starts, and a streaming generation sample is written at the
end as evidence.

Usage (Colab):  python3 evo/ontogeny.py --out /content/output
Config comes from job.json "args":
  champion_url   raw URL of the Stage-1 champion_genome.json
                 (e.g. https://raw.githubusercontent.com/agentprojectai/
                  new-ai/main/results/<prev_run>/champion_genome.json)
  corpus_repos   space-separated GitHub repos (default: pure-python)
  corpus_mb      cap on corpus bytes (default 48)
  steps, batch, seq_len, lr, eval_every, sample_bytes, max_minutes
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch

import sys as _sys
import os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from evo.genome import Genome, GraphModel          # noqa: E402
from evo.profiler import profile, survives         # noqa: E402

BOS, EOS = 1, 2
VOCAB = 262                 # 0 pad, 1 bos, 2 eos, 3..258 = bytes 0..255
DEFAULT_REPOS = ["psf/requests", "pallets/flask", "pydantic/pydantic",
                 "encode/uvicorn"]


def load_job_args():
    try:
        job = json.load(open("job.json"))
        return job.get("args", {}) or {}, job.get("run_id", "local")
    except Exception:
        return {}, "local"


def cli_provided(name):
    """True when --name/--name=value was explicitly passed on the CLI."""
    flag = "--" + name.replace("_", "-")
    return any(a == flag or a.startswith(flag + "=")
               for a in sys.argv[1:])


# ------------------------------------------------------------- tokenizer
def bytes_to_ids(b: bytes) -> np.ndarray:
    return (np.frombuffer(b, dtype=np.uint8).astype(np.int64) + 3)


def ids_to_bytes(ids) -> bytes:
    return bytes(int(i) - 3 for i in ids if 3 <= int(i) < 259)


# ------------------------------------------------------------- corpus
def build_corpus(repos, corpus_mb, outdir):
    """Fetch pure-python repos via codeload, concatenate .py/.md/.txt."""
    cache = os.path.join(outdir, "corpus_cache")
    os.makedirs(cache, exist_ok=True)
    parts, total, cap = [], 0, int(corpus_mb * 1e6)
    for repo in repos:
        name = repo.split("/")[-1]
        tar = os.path.join(cache, f"{name}.tgz")
        src = os.path.join(cache, name)
        if not os.path.isdir(src):
            for branch in ("main", "master"):
                url = f"https://codeload.github.com/{repo}/tar.gz/refs/heads/{branch}"
                r = subprocess.run(["curl", "-sfL", url, "-o", tar])
                if r.returncode == 0 and os.path.exists(tar) and \
                        os.path.getsize(tar) > 1000:
                    subprocess.run(["tar", "xzf", tar, "-C", cache])
                    os.remove(tar)
                    # codeload extracts to <name>-<ref>/ — normalize
                    import glob as _glob
                    for cand in _glob.glob(os.path.join(cache,
                                                       name + "-*")):
                        if os.path.isdir(cand):
                            os.rename(cand, src)
                            break
                    break
            else:
                print(f"[ontogeny] skip {repo} (fetch failed)", flush=True)
                continue
        n = 0
        for root, _, files in os.walk(src):
            for fn in files:
                if not fn.endswith((".py", ".md", ".txt")):
                    continue
                p = os.path.join(root, fn)
                try:
                    b = open(p, "rb").read()
                except Exception:
                    continue
                if len(b) > 2_000_000:
                    continue
                if total + len(b) > cap:
                    break
                parts.append(b)
                total += len(b)
                n += 1
            if total > cap:
                break
        print(f"[ontogeny] corpus += {repo}: {n} files, {total/1e6:.1f} MB "
              f"total", flush=True)
        if total > cap:
            break
    return b"\n\n".join(parts)


# ------------------------------------------------------------- windows
def sample_windows(data, starts, B, T, rng):
    x = np.zeros((B, T), dtype=np.int64)
    y = np.zeros((B, T), dtype=np.int64)
    for i in range(B):
        s = starts[rng.randrange(len(starts))]
        seg = data[s:s + T + 1]
        x[i, :len(seg) - 1] = seg[:-1]
        y[i, :len(seg) - 1] = seg[1:]
    xt = torch.from_numpy(x)
    yt = torch.from_numpy(y)
    return xt, yt


# ------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion-url", default="")
    ap.add_argument("--champion", default="", help="local genome json")
    ap.add_argument("--resume-pt", default="", help="state_dict URL")
    ap.add_argument("--corpus-repos", default=" ".join(DEFAULT_REPOS))
    ap.add_argument("--corpus-url", default="",
                    help="pre-built gzipped corpus URL — skips in-run "
                         "fetch so GPU minutes go to gradient updates")
    ap.add_argument("--corpus-mb", type=float, default=48.0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--warmup-short", type=int, default=0,
                    help="first N steps train at half seq_len (curriculum: "
                         "short contexts first, then the full length)")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=20260101,
                    help="model initialization and data-sampling seed")
    ap.add_argument("--optimizer", default="muon",
                    choices=["muon", "adamw"],
                    help="muon: ~1.35-2x sample efficiency (Moonlight) — "
                         "more learning per wall-minute")
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--sample-bytes", type=int, default=200)
    ap.add_argument("--max-minutes", type=float, default=90.0)
    ap.add_argument("--out", default=os.environ.get(
        "OUTPUT_DIR", "/content/output"))
    args = ap.parse_args()
    jargs, run_id = load_job_args()
    for k in ("champion_url", "resume_pt", "corpus_repos", "corpus_mb",
              "corpus_url", "steps", "batch", "seq_len", "lr", "seed",
              "warmup_short", "eval_every", "sample_bytes",
              "max_minutes", "optimizer"):
        # Dispatcher defaults come from job.json, but an explicit CLI
        # argument must win (otherwise local smoke tests silently run the
        # previous production config).
        if k in jargs and not cli_provided(k):
            setattr(args, k, type(getattr(args, k))(jargs[k]))

    # Make model initialization and both data samplers reproducible.
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    try:
        os.makedirs(args.out, exist_ok=True)
    except OSError:
        args.out = os.path.abspath("output")
        os.makedirs(args.out, exist_ok=True)
        print(f"[ontogeny] fallback outdir: {args.out}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" \
        else "cpu"
    print(f"[ontogeny] run_id={run_id} device={device} ({gpu_name}) "
          f"torch={torch.__version__}", flush=True)

    t0 = time.monotonic()
    summary = {"run_id": run_id, "device": str(device), "stage": 2,
               "status": "running"}
    summary["config"] = {
        k: getattr(args, k) for k in (
            "champion", "champion_url", "resume_pt", "corpus_repos",
            "corpus_mb", "corpus_url", "steps", "batch", "seq_len",
            "warmup_short", "lr", "seed", "optimizer", "eval_every",
            "sample_bytes", "max_minutes", "out")
    }
    curve, val_curve = [], []
    try:
        # ---- champion genome: lock the evolved graph ----
        if args.champion and os.path.exists(args.champion):
            gsrc = args.champion
        elif args.champion_url:
            gsrc = os.path.join(args.out, "champion_genome.json")
            subprocess.run(["curl", "-sfL", args.champion_url, "-o", gsrc],
                           check=True)
        else:
            raise RuntimeError("no champion genome given (--champion-url)")
        d = json.load(open(gsrc))
        stage1_params = None
        d["vocab"] = VOCAB                      # re-target I/O only
        g = Genome.from_dict(d)
        err = g.validate()
        if err:
            raise RuntimeError(f"champion genome invalid: {err}")
        model = GraphModel(g).to(device)
        nparam = sum(p.numel() for p in model.parameters())
        stage1_params = d.get("stage1_params")
        print(f"[ontogeny] champion graph locked: {len(g.nodes)} nodes, "
              f"states={list(g.states)}, vocab {VOCAB} "
              f"(stage-1 params={stage1_params}), "
              f"byte-model params={nparam}", flush=True)

        # ---- hardware gate at the new vocab ----
        prof = profile(model, probe_long=4096)
        ok, why = survives(prof)
        print(f"[ontogeny] long-context probe (4096 tok): "
              f"{'PASS' if ok else 'CULL: ' + why} "
              f"stream={prof['tokens_per_sec']:.0f} tok/s "
              f"peak_mem={prof.get('peak_stream_mem_mb', 0):.1f} MB",
              flush=True)
        if not ok:
            raise RuntimeError(f"champion fails hardware gate at vocab "
                               f"{VOCAB}: {why}")

        # ---- corpus ----
        corpus = None
        if args.corpus_url:
            gz = os.path.join(args.out, "code_corpus.txt.gz")
            r = subprocess.run(["curl", "-sfL", args.corpus_url, "-o", gz])
            if r.returncode == 0 and os.path.exists(gz):
                corpus = gzip.open(gz, "rb").read()
                print(f"[ontogeny] corpus from cache {args.corpus_url}: "
                      f"{len(corpus)/1e6:.1f} MB (no fetch time)", flush=True)
                repos = [args.corpus_url]
            else:
                print("[ontogeny] corpus cache download FAILED — falling "
                      "back to in-run repo fetch", flush=True)
        if corpus is None:
            repos = args.corpus_repos.split()
            corpus = build_corpus(repos, args.corpus_mb, args.out)
        if len(corpus) < 200_000:
            raise RuntimeError(f"corpus too small: {len(corpus)} bytes")
        data = bytes_to_ids(corpus)
        split = int(len(data) * 0.98)          # last 2% held out
        train_data, val_data = data[:split], data[split:]
        print(f"[ontogeny] corpus {len(corpus)/1e6:.1f} MB -> "
              f"{len(train_data)/1e6:.1f} MB train / "
              f"{len(val_data)/1e6:.1f} MB val", flush=True)
        summary["corpus_bytes"] = len(corpus)
        summary["repos"] = repos

        # ---- optional state_dict resume ----
        if args.resume_pt:
            pt = os.path.join(args.out, "resume.pt")
            subprocess.run(["curl", "-sfL", args.resume_pt, "-o", pt],
                           check=True)
            model.load_state_dict(torch.load(pt, map_location=device)
                                  ["state_dict"])
            print("[ontogeny] resumed stage-2 weights", flush=True)

        # ---- training ----
        from evo.muon import make_optimizer
        opt = make_optimizer(model, args.optimizer, args.lr)
        if args.optimizer == "adamw":
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=args.steps, eta_min=args.lr * 0.1)
        else:
            sched = None   # constant lr for muon (short runs)
        rng = random.Random(args.seed)
        starts = np.random.RandomState(args.seed).randint(
            0, len(train_data) - args.seq_len - 2,
            size=min(200_000, len(train_data)))
        val_starts = np.arange(0, max(1, len(val_data) - args.seq_len - 2),
                               step=max(1, (len(val_data) - args.seq_len) //
                                        64))
        best_val = float("inf")
        tokens_per_step = args.batch * args.seq_len
        print(f"[ontogeny] training {args.steps} steps "
              f"(B={args.batch} T={args.seq_len} lr={args.lr})", flush=True)
        warm_len = max(8, args.seq_len // 2)
        steps_done = 0
        for step in range(args.steps):
            if (time.monotonic() - t0) / 60 > args.max_minutes:
                print("[ontogeny] budget reached", flush=True)
                break
            if step == args.warmup_short and args.warmup_short > 0:
                print(f"[ontogeny] warmup complete; seq_len={args.seq_len}",
                      flush=True)
            cur_len = warm_len if step < args.warmup_short else args.seq_len
            X, Y = sample_windows(train_data, starts, args.batch,
                                  cur_len, rng)
            X, Y = X.to(device), Y.to(device)
            loss = model.forward_loss(X, Y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            steps_done = step + 1
            if sched is not None:
                sched.step()
            if step % 25 == 0 or step == args.steps - 1:
                curve.append([step, round(float(loss.detach()), 4)])
                print(f"  step {step}: loss={float(loss.detach()):.4f} "
                      f"lr={sched.get_last_lr()[0] if sched else args.lr:.2e} "
                      f"wall={(time.monotonic()-t0)/60:.1f}m", flush=True)
            if (step + 1) % args.eval_every == 0 or \
                    step == args.steps - 1:
                model.eval()
                with torch.no_grad():
                    vx, vy = sample_windows(val_data, val_starts,
                                            min(args.batch, 16),
                                            args.seq_len, rng)
                    vloss = float(model.forward_loss(vx.to(device),
                                                     vy.to(device)))
                val_curve.append([step + 1, round(vloss, 4)])
                best_val = min(best_val, vloss)
                print(f"  [val] step {step+1}: loss={vloss:.4f} "
                      f"bits/byte={vloss/math.log(2):.3f}", flush=True)
                model.train()
        summary["train_curve_last"] = curve[-1] if curve else None
        summary["val_best"] = best_val
        summary["bits_per_byte_best"] = (round(best_val / math.log(2), 4)
                                         if best_val < float("inf")
                                         else None)

        # ---- streaming generation sample (O(1) evidence) ----
        model.eval()
        prompt = b"\ndef "
        with torch.no_grad():
            ids = bytes_to_ids(prompt).tolist()
            for _ in range(args.sample_bytes):
                logits = model.forward_stream(
                    torch.tensor([ids], device=device))
                ids.append(int(logits[0, -1].argmax()))
        gen_ids = ids[len(bytes_to_ids(prompt)):]
        sample = ids_to_bytes([i for i in gen_ids if i >= 3])
        open(os.path.join(args.out, "sample_generation.txt"), "wb").write(
            prompt + b"\n---- model continuation ----\n" + sample)
        print(f"[ontogeny] generation sample written "
              f"({len(sample)} bytes)", flush=True)

        # ---- artifacts ----
        torch.save({"genome": g.to_dict(), "vocab": VOCAB,
                    "stage1_source": gsrc,
                    "state_dict": model.state_dict()},
                   os.path.join(args.out, "stage2_champion.pt"))
        summary.update({
            "status": "complete",
            "wall_minutes": round((time.monotonic() - t0) / 60, 1),
            "params": nparam,
            "nodes": len(g.nodes),
            "steps_done": steps_done,
        })
        print(f"[ontogeny] DONE {summary['wall_minutes']} min — "
              f"val_best={best_val:.4f} "
              f"({summary['bits_per_byte_best']} bits/byte)", flush=True)
    except Exception as e:                       # noqa: BLE001
        summary["status"] = "failed"
        summary["error"] = f"{type(e).__name__}: {str(e)[:500]}"
        print(f"[ontogeny] FAILED: {summary['error']}", flush=True)
        raise
    finally:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            if curve:
                fig, ax = plt.subplots(figsize=(7.5, 4.2))
                ax.plot([c[0] for c in curve], [c[1] for c in curve])
                if val_curve:
                    ax.plot([v[0] for v in val_curve],
                            [v[1] for v in val_curve], "r.-",
                            label="val")
                    ax.legend()
                ax.set_xlabel("step")
                ax.set_ylabel("loss (bytes, nats)")
                ax.set_title("Stage-2 ontogeny — real-code byte LM")
                fig.tight_layout()
                fig.savefig(os.path.join(args.out, "ontogeny_curve.png"),
                            dpi=110)
                plt.close(fig)
        except Exception:
            pass
        json.dump({"train": curve, "val": val_curve},
                  open(os.path.join(args.out, "ontogeny_curve.json"), "w"))
        json.dump(summary,
                  open(os.path.join(args.out, "summary.json"), "w"),
                  indent=1)
        print(f"[ontogeny] summary.json written (status="
              f"{summary['status']})", flush=True)


if __name__ == "__main__":
    main()
