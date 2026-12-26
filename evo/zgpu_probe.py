#!/usr/bin/env python3
"""ZeroGPU contract probe — costs only a few seconds of GPU budget.

ZeroGPU exposes a real CUDA device inside an @spaces.GPU function, not
necessarily at module scope. The probe therefore runs inside that
 decorator when the spaces runtime is available, and also works as a
plain local script for CPU testing.

It reports:
  1. Whether this script is executed and whether stdout propagates.
  2. Writable artifact locations and the runtime/output environment.
  3. Torch, Gradio/spaces, argv, and real GPU forward/backward availability.

The final line is one JSON object prefixed by ZGPU_PROBE_RESULT.
"""
from __future__ import annotations

import json
import os
import sys

_SPACES = None
_SPACES_ERROR = None


def _probe():
    report = {
        "probe": True,
        "cwd": os.getcwd(),
        "argv": sys.argv[:6],
        "hostname": os.uname().nodename if hasattr(os, "uname") else None,
        "uid": os.getuid() if hasattr(os, "getuid") else None,
        "spaces_module": _SPACES is not None,
        "spaces_error": _SPACES_ERROR,
        "gradio_loaded": "gradio" in sys.modules,
    }
    if _SPACES is not None:
        report["spaces_attrs"] = [
            a for a in dir(_SPACES) if not a.startswith("_")
        ][:20]
    report["env"] = {
        k: v for k, v in os.environ.items()
        if any(s in k.upper() for s in
               ("OUT", "DIR", "GPU", "CUDA", "JOB", "RUN", "SPACE"))
    }
    report["main_module"] = getattr(
        sys.modules.get("__main__"), "__file__", None)

    try:
        import torch
        report["torch"] = torch.__version__
        report["cuda"] = torch.cuda.is_available()
        if report["cuda"]:
            report["gpu"] = torch.cuda.get_device_name(0)
            # Three-second real GPU math check, including gradients.
            x = torch.randn(64, 64, device="cuda", requires_grad=True)
            w = torch.randn(64, 64, device="cuda", requires_grad=True)
            (x @ w).sum().backward()
            report["gpu_math_ok"] = bool(
                x.grad is not None and w.grad is not None)
    except Exception as e:                       # noqa: BLE001
        report["torch_error"] = f"{type(e).__name__}: {str(e)[:160]}"

    markers = []
    dirs = ["/content/output", os.path.abspath("output"), "/tmp/output"]
    if os.environ.get("OUTPUT_DIR"):
        dirs.insert(0, os.environ["OUTPUT_DIR"])
    for d in dict.fromkeys(dirs):
        try:
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, "zgpu_probe_marker.json")
            with open(p, "w") as f:
                json.dump({"probe_seen_at_dir": d}, f)
            markers.append(d)
        except Exception as e:                   # noqa: BLE001
            markers.append(f"{d}: UNWRITABLE {type(e).__name__}")
    report["writable_dirs"] = markers
    return report


def main():
    global _SPACES, _SPACES_ERROR
    try:
        import spaces  # noqa: F401  (HF ZeroGPU runtime module)
        _SPACES = spaces
    except Exception as e:                       # noqa: BLE001
        _SPACES_ERROR = f"{type(e).__name__}: {str(e)[:100]}"

    report = None
    wrapper_error = None
    if _SPACES is not None:
        try:
            @_SPACES.GPU(duration=30)
            def gpu_probe():
                return _probe()

            report = gpu_probe()
        except Exception as e:                   # noqa: BLE001
            wrapper_error = f"{type(e).__name__}: {str(e)[:160]}"
            # A CPU fallback still answers whether the script was invoked.
            try:
                report = _probe()
            except Exception as fallback_error:  # noqa: BLE001
                wrapper_error += "; fallback: " + str(fallback_error)[:100]
    else:
        try:
            report = _probe()
        except Exception as e:                   # noqa: BLE001
            wrapper_error = f"{type(e).__name__}: {str(e)[:160]}"

    if report is None:
        report = {"probe": True, "error": wrapper_error or "no report"}
    if wrapper_error:
        report["wrapper_error"] = wrapper_error
    print("ZGPU_PROBE_RESULT " + json.dumps(report), flush=True)
    print("ZGPU_PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
