"""Numerical parity check: parse model.bin -> torch forward -> compare top-5
next-token logits against the C++ runner (--dump-top). Quantized weights,
fp32 activations on both sides; C++ additionally quantizes activations per
token, so we expect high (not perfect) top-1 agreement.

python scripts/parity.py --model M --prompts P --prompt-n 64 --top 5
"""
import argparse
import re
import struct
import subprocess
import sys

import numpy as np
import torch

from slm.common import SPECS
from slm.models import SLM


def read_bin(path):
    with open(path, "rb") as f:
        magic = struct.unpack("<I", f.read(4))[0]
        assert magic == 0x314D4C53, hex(magic)
        idea = f.read(16).split(b"\0")[0].decode()
        L, d, heads, kv, ffn, V, K, mtp_k, n_tensors = struct.unpack("<9I", f.read(36))
        recs = []
        for _ in range(n_tensors):
            nlen = struct.unpack("<B", f.read(1))[0]
            name = f.read(nlen).decode()
            dtype = struct.unpack("<B", f.read(1))[0]
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{nd}I", f.read(4 * nd)))
            scale = struct.unpack("<f", f.read(4))[0]
            nb = struct.unpack("<Q", f.read(8))[0]
            data = f.read(nb)
            recs.append((name, dtype, dims, scale, data))
    return dict(idea=idea, L=L, d=d, heads=heads, kv=kv, ffn=ffn, V=V, K=K,
                mtp_k=mtp_k, recs=recs)


def dequant_records(binpath):
    b = read_bin(binpath)
    spec = SPECS[b["idea"]]
    model = SLM(spec)
    sd = model.state_dict()
    orig_keys = set(sd.keys())
    by_name = {r[0]: r for r in b["recs"]}
    for name, dtype, dims, scale, data in b["recs"]:
        # exporter writes moe experts as "blocks.N.eK.<part>.weight";
        # the nn.Module param is "blocks.N.experts.K.<part>.weight".
        # the learned router record is "router.weight"; the param is "gate.weight".
        key = re.sub(r"\.e(\d+)\.", r".experts.\1.", name)
        key = re.sub(r"\.router\.weight$", ".gate.weight", key)
        if dtype == 0:  # int8
            a = np.frombuffer(data, dtype=np.int8).reshape(dims).astype(np.float32) * scale
            sd[key] = torch.from_numpy(a.copy())
        elif dtype == 2:
            sd[key] = torch.from_numpy(np.frombuffer(data, dtype=np.float32).reshape(dims).copy())
        elif dtype == 1:  # ternary packed + companion alpha
            alpha = np.frombuffer(by_name[name + ".alpha"][4], dtype=np.float32)
            packed = np.frombuffer(data, dtype=np.uint8)
            c = np.zeros(dims[0] * dims[1], dtype=np.uint8)
            c[0::4] = packed & 3
            c[1::4] = (packed >> 2) & 3
            c[2::4] = (packed >> 4) & 3
            c[3::4] = (packed >> 6) & 3
            vals = np.where(c == 1, 1.0, np.where(c == 2, -1.0, 0.0))
            vals = (vals * alpha.repeat(dims[1]).astype(np.float32)).reshape(dims)
            # exporter record name is "ffn.gate" / "qkv" / "attn_o" -> param name
            key = name if name.endswith(".weight") or name in ("emb.weight",) else name + ".weight"
            if key == "emb.weight.weight":
                key = "emb.weight"
            key = re.sub(r"\.e(\d+)\.", r".experts.\1.", key)
            sd[key] = torch.from_numpy(vals.astype(np.float32))
    # companion/buffer records that are not state_dict params:
    #   *.alpha (ternary scale vectors), omega0 (non-persistent buffer),
    #   head* (mtp heads are consumed by the C++ runner only; parity
    #   compares dense next-token logits which never use them)
    unexpected = {k for k in (set(sd.keys()) - orig_keys)
                  if not (k.endswith(".alpha") or k.endswith("omega0")
                          or k.startswith("head"))}
    if unexpected:
        raise AssertionError(f"records not matching any model param: {sorted(unexpected)[:6]}")
    model.load_state_dict(sd, strict=False)
    # record weights are already the codes x alpha reconstruction the runner
    # uses — disable TernaryLinear's STE re-quantization for parity
    from slm.models import TernaryLinear
    for mod in model.modules():
        if isinstance(mod, TernaryLinear):
            mod.prequantized = True
    # omega0 is a non-persistent buffer: take from record if present
    for i, blk in enumerate(model.blocks):
        rk = f"blocks.{i}.omega0"
        if rk in by_name:
            blk.omega0.copy_(torch.from_numpy(
                np.frombuffer(by_name[rk][4], dtype=np.float32).copy()))
    return model, b


def torch_top5(model, ids, top=5):
    with torch.no_grad():
        h = model.hidden(torch.tensor([ids]))
        logits = (h[:, -1] @ model.emb.weight.t().float()).squeeze(0)
        vals, idx = torch.topk(logits, top)
    return [(int(i), float(v)) for v, i in zip(vals, idx)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--runner", default="./runner/slm_bench")
    ap.add_argument("--prompt-n", type=int, default=64)
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()

    model, b = dequant_records(args.model)
    with open(args.prompts) as f:
        ids = [int(x) for x in f.readline().split()[: args.prompt_n]]
    t5 = torch_top5(model, ids, args.top)
    print("TORCH_TOP5:", " ".join(f"{i}:{v:.5f}" for i, v in t5))

    r = subprocess.run(
        [args.runner, "--model", args.model, "--prompts", args.prompts,
         "--prompt-len", str(len(ids)), "--gen", "1", "--dump-top", str(args.top),
         "--out", "/tmp/parity_bench.json", "--samples", "/tmp/parity_samples.txt"],
        capture_output=True, text=True,
    )
    cxx_line = [l for l in r.stdout.splitlines() if l.startswith("CXX_TOP5:")]
    if not cxx_line:
        print("NO CXX OUTPUT; stderr:", r.stderr[-500:])
        sys.exit(1)
    print(cxx_line[0])
    c5 = []
    for tok in cxx_line[0].split(":", 1)[1].split():
        i, v = tok.split(":")
        c5.append((int(i), float(v)))
    top1_ok = t5[0][0] == c5[0][0]
    overlap = len(set(i for i, _ in t5) & set(i for i, _ in c5))
    print(f"PARITY: top1 {'MATCH' if top1_ok else 'DIFF'} | top-{args.top} overlap {overlap}/{args.top}")
    sys.exit(0 if top1_ok else 2)


if __name__ == "__main__":
    main()
