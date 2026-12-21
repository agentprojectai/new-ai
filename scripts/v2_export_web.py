"""Export a V2 proposer checkpoint to the web engine's bundle format.

Format:  manifest.json (arch + tensor table)  +  weights.f32 (concatenated
little-endian float32 tensors, in table order).

  python3 scripts/v2_export_web.py --arch plain --ctx 256 \
      --checkpoint work/v2_plain2_avg.pt --out weft-web/v2-model
"""
import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from v2_train_proposer import ProposerLM, ConvProposer, ConvARProposer  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["plain", "conv", "convar"],
                    required=True)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True,
                    help="prefix; writes <out>_manifest.json + <out>.f32")
    args = ap.parse_args()

    cls = {"plain": ProposerLM, "conv": ConvProposer,
           "convar": ConvARProposer}[args.arch]
    model = cls(ctx=args.ctx)
    sd = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(sd)
    model.eval()

    tensors, offset = [], 0
    blob = bytearray()
    for name in sorted(sd.keys()):
        t = sd[name].detach().float().contiguous()
        raw = t.numpy().tobytes()
        tensors.append({"name": name, "shape": list(t.shape),
                        "offset": offset, "bytes": len(raw)})
        blob += raw
        offset += len(raw)

    manifest = {
        "arch": args.arch,
        "ctx": args.ctx,
        "d": 384, "layers": 6, "heads": 6, "ffn": 1536, "vocab": 128,
        "stride": getattr(cls, "STRIDE", None),
        "params": sum(v.numel() for v in sd.values()),
        "tensors": tensors,
        "total_bytes": offset,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + "_manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    with open(args.out + ".f32", "wb") as f:
        f.write(blob)
    print(f"exported {args.out}_manifest.json + {args.out}.f32 "
          f"({offset:,} bytes fp32, {manifest['params']:,} params)")


if __name__ == "__main__":
    main()
