#!/usr/bin/env python3
"""Run ontogeny inside ZeroGPU's @spaces.GPU execution window.

Use this as job.json's script for a ZeroGPU burst. Importing spaces
before torch is required by the ZeroGPU runtime. Locally (or in Colab)
the same entry point falls back to a plain CPU/GPU invocation so the
runner can be smoke-tested without a ZeroGPU account.

The job's top-level output_dir is honored unless --out is explicitly
provided. On an unwritable /content/output, ontogeny falls back to
./output as before.
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _has_cli_out():
    return any(a == "--out" or a.startswith("--out=")
               for a in sys.argv[1:])


def _invoke_ontogeny():
    if not _has_cli_out():
        output = os.environ.get("OUTPUT_DIR")
        if not output:
            try:
                with open(os.path.join(ROOT, "job.json")) as f:
                    output = json.load(f).get("output_dir")
            except Exception:
                output = None
        if output:
            sys.argv.extend(["--out", output])
    # Import after spaces so the runtime can patch CUDA before torch init.
    from evo import ontogeny
    ontogeny.main()


def main():
    try:
        import spaces
    except ImportError:
        _invoke_ontogeny()
        return
    try:
        duration = int(os.environ.get("ZGPU_DURATION", "180"))
    except ValueError:
        duration = 180

    @spaces.GPU(duration=duration)
    def gpu_ontogeny():
        _invoke_ontogeny()

    gpu_ontogeny()


if __name__ == "__main__":
    main()
