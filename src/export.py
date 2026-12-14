"""
Export a trained TDR-Net checkpoint to a compact binary format for the C runtime.

Format (little-endian, self-describing tensors):
  magic: b"TD01" (4 bytes)
  int32: vocab_size
  int32: d_model
  int32: n_layers
  int32: d_ffn
  int32: conv_kernel
  int32: n_tensors
  for each tensor:
    int32: name_len
    bytes: name (utf-8)
    int32: ndim
    int32[ndim]: shape
    int32: dtype (0=float32, 1=int8)
    int32: nbytes
    bytes: data

Ternary linear weights are exported as:
  <name>.weight_ternary  (int8, values in {-1,0,1})
  <name>.scale           (float32, per output channel, shape [out,1])
Other params (embeddings, norms, conv weights) are exported as float32.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from tdr_net import TDRNet, TDRConfig


def write_tensor(f, name: str, arr: torch.Tensor, dtype_code: int):
    data = arr.detach().cpu().contiguous().numpy().tobytes()
    name_b = name.encode("utf-8")
    f.write(struct.pack("<i", len(name_b)))
    f.write(name_b)
    f.write(struct.pack("<i", arr.ndim))
    for d in arr.shape:
        f.write(struct.pack("<i", int(d)))
    f.write(struct.pack("<i", dtype_code))
    f.write(struct.pack("<i", len(data)))
    f.write(data)
    return len(data)


def export_model(model: TDRNet, out_path: str):
    cfg = model.cfg
    tensors = []

    # embedding
    tensors.append(("embed.weight", model.embed.weight.detach().cpu().float(), 0))

    for i, block in enumerate(model.blocks):
        p = f"blocks.{i}"
        # norm1
        tensors.append((f"{p}.norm1.weight", block.norm1.weight.detach().cpu().float(), 0))
        # conv
        tensors.append((f"{p}.dwconv.weight", block.dwconv.weight.detach().cpu().float(), 0))
        # ternary linears
        for lname, layer in [("w_gate", block.w_gate), ("w_value", block.w_value), ("w_out", block.w_out)]:
            wq, scale = layer.quantized_weight()
            tensors.append((f"{p}.{lname}.weight_ternary", wq.cpu(), 1))
            tensors.append((f"{p}.{lname}.scale", scale.detach().cpu().float(), 0))
        # norm2
        tensors.append((f"{p}.norm2.weight", block.norm2.weight.detach().cpu().float(), 0))
        # ffn
        for lname, layer in [("w_gate", block.ffn.w_gate), ("w_up", block.ffn.w_up), ("w_down", block.ffn.w_down)]:
            wq, scale = layer.quantized_weight()
            tensors.append((f"{p}.ffn.{lname}.weight_ternary", wq.cpu(), 1))
            tensors.append((f"{p}.ffn.{lname}.scale", scale.detach().cpu().float(), 0))

    # final norm
    tensors.append(("norm_f.weight", model.norm_f.weight.detach().cpu().float(), 0))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    with open(out, "wb") as f:
        f.write(b"TD01")
        f.write(struct.pack("<iiiii", cfg.vocab_size, cfg.d_model, cfg.n_layers, cfg.d_ffn, cfg.conv_kernel))
        f.write(struct.pack("<i", len(tensors)))
        for name, arr, dtype_code in tensors:
            total_bytes += write_tensor(f, name, arr, dtype_code)

    file_size = out.stat().st_size
    manifest = {
        "format": "TD01",
        "config": {
            "vocab_size": cfg.vocab_size,
            "d_model": cfg.d_model,
            "n_layers": cfg.n_layers,
            "d_ffn": cfg.d_ffn,
            "conv_kernel": cfg.conv_kernel,
        },
        "n_tensors": len(tensors),
        "file_bytes": file_size,
        "file_mb": round(file_size / 1e6, 4),
        "tensor_data_bytes": total_bytes,
        "names": [n for n, _, _ in tensors],
    }
    with open(str(out) + ".json", "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def load_checkpoint(path: str) -> TDRNet:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg_d = ck["config"]
    cfg = TDRConfig(
        vocab_size=cfg_d.get("vocab_size", 256),
        d_model=cfg_d["d_model"],
        n_layers=cfg_d["n_layers"],
        d_ffn=cfg_d["d_ffn"],
        conv_kernel=cfg_d.get("conv_kernel", 4),
    )
    model = TDRNet(cfg)
    model.load_state_dict(ck["model_state"])
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model = load_checkpoint(args.checkpoint)
    manifest = export_model(model, args.out)
    print(json.dumps(manifest, indent=2))
    print(f"Exported to {args.out} ({manifest['file_mb']} MB)")


if __name__ == "__main__":
    main()
