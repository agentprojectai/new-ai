"""Command-line interface for PocketLM."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .model import PocketLM


def _read_text(args: argparse.Namespace) -> list[str]:
    if args.text:
        return [Path(args.text).read_text(encoding="utf-8")]
    bundled = Path(__file__).resolve().parent.parent / "data" / "demo.txt"
    return [bundled.read_text(encoding="utf-8")]


def main() -> int:
    parser = argparse.ArgumentParser(prog="pocketlm", description="Tiny CPU-only suffix-backoff language model")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train a compact model")
    train.add_argument("--text", help="UTF-8 text file; defaults to the bundled demo corpus")
    train.add_argument("--out", default="models/pocketlm.json.gz")
    train.add_argument("--max-order", type=int, default=5)
    train.add_argument("--context-budget", type=int, default=12000)
    train.add_argument("--alpha", type=float, default=4.0)

    sample = commands.add_parser("sample", help="generate a short continuation")
    sample.add_argument("--model", required=True)
    sample.add_argument("--prompt", default="")
    sample.add_argument("--tokens", type=int, default=40)
    sample.add_argument("--seed", type=int, default=0)
    sample.add_argument("--temperature", type=float, default=0.85)

    evaluate = commands.add_parser("evaluate", help="measure perplexity on text")
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--text", help="UTF-8 evaluation file; defaults to demo corpus")

    args = parser.parse_args()
    if args.command == "train":
        start = time.perf_counter()
        model = PocketLM.train(_read_text(args), args.max_order, args.context_budget, args.alpha)
        model.save(args.out)
        elapsed = time.perf_counter() - start
        print(json.dumps({"model": args.out, "seconds": round(elapsed, 6),
                          "contexts": model.context_count, "edges": model.edge_count,
                          "vocabulary": len(model.vocab), "max_order": model.max_order,
                          "model_bytes": Path(args.out).stat().st_size}, sort_keys=True))
    elif args.command == "sample":
        model = PocketLM.load(args.model)
        print(model.sample(args.prompt, args.tokens, args.seed, args.temperature))
    else:
        model = PocketLM.load(args.model)
        validation_path = Path(__file__).resolve().parent.parent / "data" / "validation.txt"
        text = Path(args.text).read_text(encoding="utf-8") if args.text else validation_path.read_text(encoding="utf-8")
        print(json.dumps(model.evaluate(text), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
