"""V2: held-out val comparison across checkpoints/architectures.

Protocol (fixed, so numbers are comparable):
  * data: shard-0's held-out slice from load_code(8M, shard 0, 2)
    (the last 1% of corpus files[0::2] — never trained on by shard 0;
    shard-1 models never saw these files at all);
  * 100 random windows per model, seeded (torch.manual_seed(42));
  * plain models: 256-byte windows (their context), conv models:
    1024-byte windows (their context) — same slice, same seed,
    window counts chosen so both cover the slice densely;
  * report mean negative log-likelihood in nats/byte (lower = better).

Usage:
  python3 scripts/v2_val_eval.py \
      --ckpt work/v2_plain2_avg.pt:plain:256 \
      --ckpt work/v2_conv3_avg.pt:conv:1024
"""
import argparse
import os
import sys

# pin threads BEFORE torch loads: evals run alongside trainings, and
# default thread counts thrash cores (measured 5x slowdown under load)
os.environ.setdefault("OMP_NUM_THREADS", "2")

import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from v2_train_proposer import (  # noqa: E402
    ProposerLM, ConvProposer, ConvARProposer, load_code, get_batch,
    get_batch_grouped, get_batch_anchored, def_offsets, set_eos)

CHARS = 8_000_000
SHARD, N_SHARDS = 0, 2
WINDOWS = 100


def evaluate(model, arch, ctx, val, seed=42, anchor=False):
    torch.manual_seed(seed)
    fn = get_batch if arch == "plain" else get_batch_grouped
    tot, n = 0.0, 0
    offs = def_offsets(val) if anchor else None
    with torch.no_grad():
        for _ in range(WINDOWS):
            if anchor:
                tail = 1 if arch == "plain" else 4
                x, y = get_batch_anchored(val, 4, ctx, offs, tail)
            else:
                x, y = fn(val, 4, ctx)
            _, loss = model(x, y)
            tot += float(loss)
            n += 1
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True,
                    help="path:arch:ctx (repeatable)")
    ap.add_argument("--window", type=int, default=None,
                    help="evaluate with N-byte windows regardless of the "
                         "model's ctx (N <= ctx; isolates model quality "
                         "from window-length effects)")
    ap.add_argument("--d", type=int, default=384,
                    help="model width (must match training)")
    ap.add_argument("--layers", type=int, default=6,
                    help="model depth (must match training)")
    ap.add_argument("--shuffle-files", type=int, default=None, metavar="SEED",
                    help="seeded shuffle of the file order before packing "
                         "(must match training for the same val slice)")
    ap.add_argument("--anchor", action="store_true",
                    help="score def/class-anchored windows instead of "
                         "random ones (capability-aligned metric; NOT "
                         "comparable to random-window numbers)")
    ap.add_argument("--eos", action="store_true",
                    help="AN30: val slice from the EOS-packing (byte 12 "
                         "between files) — must match training --eos")
    args = ap.parse_args()

    if args.eos:
        set_eos(True)
    _, val = load_code(CHARS, SHARD, N_SHARDS, shuffle_seed=args.shuffle_files,
                       eos=args.eos)
    print(f"held-out slice: {len(val):,} bytes (shard {SHARD}/{N_SHARDS})")
    for spec in args.ckpt:
        path, arch, ctx = spec.rsplit(":", 2)
        ctx = int(ctx)
        cls = {"plain": ProposerLM, "conv": ConvProposer,
               "convar": ConvARProposer}[arch]
        m = cls(d=args.d, layers=args.layers, ctx=ctx)
        m.load_state_dict(torch.load(path, map_location="cpu"))
        m.eval()
        win = args.window if args.window else ctx
        assert win <= ctx, "--window must be <= model ctx"
        nll = evaluate(m, arch, win, val, anchor=args.anchor)
        name = os.path.basename(path)
        print(f"{name:28s} arch={arch:5s} ctx={ctx:4d} win={win:4d}  "
              f"val NLL = {nll:.3f} nats/byte")


if __name__ == "__main__":
    main()
