"""Entry point: python -m slm.data --dir data  — fetch + report byte-token arrays."""
import argparse
import json

from .common import prepare_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data")
    ap.add_argument("--train-bytes", type=int, default=90 * 1024 * 1024)
    args = ap.parse_args()
    d = prepare_data(args.dir, train_bytes=args.train_bytes)
    print(json.dumps({
        "train_bytes": d["train_bytes"],
        "valid_bytes": d["valid_bytes"],
        "train_tokens": int(len(d["train"])),
        "valid_tokens": int(len(d["valid"])),
    }))


if __name__ == "__main__":
    main()
