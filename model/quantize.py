"""Pack ternary weights to 2 bits/weight and report compression."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from model.recurbit import CONFIGS, RecurBitConfig, RecurBitLM, pack_ternary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="medium", choices=["small", "medium", "large"])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg_dict = ck["config"]
    cfg = RecurBitConfig(**cfg_dict)
    model = RecurBitLM(cfg)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    packed = pack_ternary(model)
    os.makedirs(args.out_dir, exist_ok=True)
    tag = args.config
    out_path = os.path.join(args.out_dir, f"packed_{tag}.npz")
    np.savez_compressed(out_path, **packed)
    tw = int(packed["_total_weights"][0]); tb = int(packed["_total_bytes"][0])
    fp32 = tw * 4
    report = {
        "config": tag, "params": model.count_params(),
        "ternary_weights": tw, "packed_bytes": tb,
        "fp32_bytes": fp32, "compression_ratio": fp32 / max(tb, 1),
        "bits_per_weight": 8 * tb / max(tw, 1),
        "packed_file": out_path, "packed_file_bytes": os.path.getsize(out_path),
    }
    rep_path = os.path.join(args.out_dir, f"quantize_{tag}.json")
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(args.out_dir, f"quantize_{tag}.log"), "w") as f:
        f.write(f"[quantize] {json.dumps(report, indent=2)}\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
