#!/usr/bin/env python3
"""Arm-hunt job driver (AN33): run ONE experiment arm end-to-end on a
fleet VM — train, E6 eval, analyzer + bind-taxonomy — and write a
metrics.txt the collect job turns into the fleet-wide table.

Reads the arm config from $ARM_JSON (env) or arm.json. Defaults live
HERE (one place), so arms_json entries only override what they test.

Usage: ARM_JSON='{"name":"t14","steps":1000}' python3 arm_hunt_job.py
"""
import json
import os
import shlex
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)


def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def main():
    raw = os.environ.get("ARM_JSON") or open("arm.json").read()
    arm = json.loads(raw)
    name = arm.get("name", "arm")
    steps = int(arm.get("steps", 1000))
    chars = int(arm.get("chars", 2_000_000))
    ctx = int(arm.get("ctx", 512))
    d = int(arm.get("d", 384))
    layers = int(arm.get("layers", 6))
    arch = arm.get("arch", "plain")
    seed = int(arm.get("seed", 0))
    limit = int(arm.get("limit", 40))
    max_tokens = int(arm.get("max_tokens", 512))
    extra = shlex.split(arm.get("extra_args", ""))
    eos = bool(arm.get("eos", False)) and "--eos" not in extra
    save_ckpt = bool(arm.get("save_ckpt", False))

    os.makedirs("work", exist_ok=True)
    ckpt = f"work/{name}.pt"
    scr = f"work/SCR_E6_{name}.jsonl"
    metrics = f"work/{name}_metrics.txt"

    train = [sys.executable, "scripts/v2_train_proposer.py",
             "--arch", arch, "--ctx", ctx, "--d", d, "--layers", layers,
             "--steps", steps, "--chars", chars, "--seed", seed,
             "--shard", int(arm.get("shard", 0)),
             "--num-shards", int(arm.get("num_shards", 1)),
             "--out", ckpt] + (["--eos"] if eos else []) + extra
    run(train)

    run([sys.executable, "scripts/v2_humaneval_eval.py",
         "--backend", "proposer", "--checkpoint", ckpt, "--arch", arch,
         "--ctx", ctx, "--d", d, "--layers", layers,
         "--limit", limit, "--max-tokens", max_tokens,
         "--out", scr])

    # analyzer + bind taxonomy -> one metrics file
    with open(metrics, "w") as f:
        f.write(f"ARM {name}  arch={arch} ctx={ctx} d={d} L={layers} "
                f"steps={steps} chars={chars} seed={seed} "
                f"extra={' '.join(extra)}{' --eos' if eos else ''}\n")
        f.write(open(ckpt + ".metrics.json").read() + "\n")
        for script in ("scripts/e6_analyze.py",
                       "scripts/e6_failure_taxonomy.py"):
            out = subprocess.run(
                [sys.executable, script, scr],
                capture_output=True, text=True)
            f.write(out.stdout + out.stderr)
    print(open(metrics).read(), flush=True)

    # stage artifacts (ckpt only when asked — artifact storage is tight)
    os.makedirs("arm_out", exist_ok=True)
    for p in (metrics, scr, ckpt + ".metrics.json"):
        if os.path.exists(p):
            run(["cp", p, "arm_out/"])
    if save_ckpt and os.path.exists(ckpt):
        run(["cp", ckpt, "arm_out/"])


if __name__ == "__main__":
    main()
