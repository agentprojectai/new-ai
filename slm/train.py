"""Unified trainer with hard wall-clock deadline, param-match gate, eval, export.

python -m slm.train --idea dense --out experiments/logs/w1/dense --deadline-s 380
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time

import numpy as np
import torch

from .common import SPECS, VOCAB, prepare_data, sample_batch
from .export import export_model, quantize_inplace_i8
from .models import SLM, param_count


def lr_at(step: int, warm: int, total: int, base: float = 3e-4, floor: float = 1e-5) -> float:
    if step < warm:
        return base * (step + 1) / warm
    t = min(1.0, (step - warm) / max(1, total - warm))
    return floor + 0.5 * (base - floor) * (1 + math.cos(math.pi * t))


@torch.no_grad()
def eval_ppl(model, valid: np.memmap, seq: int, tokens: int, batch: int = 64) -> float:
    model.eval()
    n = min(tokens, len(valid) - seq - 1)
    n = (n // seq) * seq
    offs = np.arange(0, n - seq, seq)[: n // seq]
    nll_sum, n_tok = 0.0, 0
    for i in range(0, len(offs), batch):
        idx = offs[i:i + batch, None] + np.arange(seq + 1)[None, :]
        buf = torch.from_numpy(np.asarray(valid[idx], dtype=np.int64))
        out = model(buf[:, :-1], buf[:, 1:])
        nll_sum += float(out["nll_sum"])
        n_tok += int(out["n_tokens"])
    model.train()
    return math.exp(nll_sum / max(1, n_tok))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idea", required=True, choices=list(SPECS.keys()))
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline-s", type=float, default=380.0)
    ap.add_argument("--steps", type=int, default=100000)  # deadline is the real cap
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--eval-tokens", type=int, default=32768)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--allow-param-ratio", action="store_true",
                    help="skip the +/-5%% param gate vs dense (agentic track)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "train.log")
    logf = open(log_path, "a", buffering=1)

    def log(msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    t_data0 = time.monotonic()
    data = prepare_data(args.data_dir)
    log(f"data: train={data['train_bytes']}B valid={data['valid_bytes']}B "
        f"({time.monotonic()-t_data0:.1f}s)")

    spec = SPECS[args.idea]
    model = SLM(spec)
    P = sum(p.numel() for p in model.parameters())
    ctrl = param_count(SPECS["dense"])
    ratio = P / ctrl
    log(f"idea={args.idea} params={P:,} control={ctrl:,} ratio={ratio:.4f}")
    if abs(ratio - 1.0) > 0.05 and not args.allow_param_ratio:
        # Gate: param-match vs dense control within +/-5% (waves)
        raise SystemExit(f"PARAM GATE FAIL: {args.idea} ratio {ratio:.4f}")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1},
         {"params": nodecay, "weight_decay": 0.0}],
        lr=3e-4, betas=(0.9, 0.95), eps=1e-8,
    )

    history = []
    best_ppl = float("inf")
    t_train0 = time.monotonic()
    hard = t_train0 + max(30.0, args.deadline_s - 35.0)  # reserve eval/export time
    step = 0
    model.train()
    while step < args.steps:
        if time.monotonic() > hard:
            log(f"deadline hit at step {step}")
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, 50, 600)
        x, y = sample_batch(data["train"], args.batch, args.seq, rng)
        out = model(x, y)
        loss = out["main_loss"] + out["aux_loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 25 == 0:
            log(f"step={step} loss={float(loss):.4f} lr={opt.param_groups[0]['lr']:.2e}")
        if step % args.eval_every == 0:
            ppl = eval_ppl(model, data["valid"], args.seq, args.eval_tokens)
            best_ppl = min(best_ppl, ppl)
            history.append({"step": step, "ppl": round(ppl, 4)})
            log(f"eval step={step} val_ppl={ppl:.3f}")

    train_s = time.monotonic() - t_train0
    tokens_trained = step * args.batch * args.seq

    # Final eval (fp32-as-trained), export, quantized eval
    val_ppl = eval_ppl(model, data["valid"], args.seq, args.eval_tokens)
    best_ppl = min(best_ppl, val_ppl)
    history.append({"step": step, "ppl": round(val_ppl, 4)})
    log(f"final step={step} val_ppl={val_ppl:.3f} train_s={train_s:.1f}")

    bin_path = os.path.join(args.out, "model.bin")
    n_rec = export_model(model, bin_path)
    log(f"exported {n_rec} records -> {bin_path} "
        f"({os.path.getsize(bin_path)/1e6:.1f} MB)")

    val_ppl_q = val_ppl  # ternary forward is already quantized -> equal by construction
    if not spec.ternary:
        nq = quantize_inplace_i8(model)
        val_ppl_q = eval_ppl(model, data["valid"], args.seq, args.eval_tokens)
        log(f"quantized eval ({nq} tensors): val_ppl_q={val_ppl_q:.3f}")

    # Greedy prompts from the validation split (byte ids)
    valid = data["valid"]
    prompts = []
    for off in (0, 500_000, 2_000_000, 8_000_000):
        off = min(off, len(valid) - 65)
        prompts.append(" ".join(str(int(b)) for b in valid[off:off + 64]))
    with open(os.path.join(args.out, "prompts.txt"), "w") as f:
        f.write("\n".join(prompts) + "\n")

    metrics = {
        "idea": args.idea,
        "params": int(P),
        "control_params": int(ctrl),
        "params_ratio": round(ratio, 4),
        "steps_done": step,
        "tokens_trained": int(tokens_trained),
        "train_time_s": round(train_s, 1),
        "val_ppl": round(val_ppl, 4),
        "val_ppl_q": round(val_ppl_q, 4),
        "best_val_ppl": round(best_ppl, 4),
        "eval_history": history,
        "deadline_s": args.deadline_s,
        "batch": args.batch,
        "seq": args.seq,
        "seed": args.seed,
        "spec": {"L": spec.L, "d": spec.d, "ffn": spec.ffn, "heads": spec.heads,
                 "kv": spec.kv, "K": spec.K, "mtp_k": spec.mtp_k},
        "model_bytes": os.path.getsize(bin_path),
        "torch": torch.__version__,
        "host": platform.platform(),
    }
    with open(os.path.join(args.out, "metrics_train.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    log(f"DONE val_ppl={val_ppl:.3f} val_ppl_q={val_ppl_q:.3f} steps={step}")
    logf.close()


if __name__ == "__main__":
    main()
