#!/usr/bin/env python3
"""ZeroGPU contract probe — costs ~seconds of the daily budget.

Answers, with one tiny run:
  1. Does the gpuss space execute the submitted script at all?
  2. Which output directories are writable (and where do artifacts go)?
  3. Does script stdout propagate to results/<run_id>/console.log?
  4. Torch/CUDA availability inside the space?

It prints ONE final JSON line (self-report) and writes marker files to
every plausible output location. No real GPU work.
"""
from __future__ import annotations

import json
import os
import sys

report = {"probe": True, "cwd": os.getcwd(), "argv": sys.argv[:6]}

# ---- environment survey ----
report["env_keys"] = [k for k in os.environ
                      if any(s in k.upper() for s in
                             ("OUT", "DIR", "GPU", "CUDA", "JOB", "RUN"))]
report["uid"] = os.getuid() if hasattr(os, "getuid") else None
report["hostname"] = os.uname().nodename if hasattr(os, "uname") else None

# ---- runtime introspection: are we inside a ZeroGPU/Gradio space? ----
report["gradio_loaded"] = "gradio" in sys.modules
try:
    import spaces  # noqa: F401  (HF ZeroGPU runtime module)
    report["spaces_module"] = True
    report["spaces_attrs"] = [a for a in dir(spaces)
                              if not a.startswith("_")][:20]
except Exception as e:                       # noqa: BLE001
    report["spaces_module"] = False
    report["spaces_error"] = f"{type(e).__name__}: {str(e)[:80]}"
report["main_module"] = sys.modules.get("__main__").__file__ \
    if getattr(sys.modules.get("__main__"), "__file__", None) else None

try:
    import torch
    report["torch"] = torch.__version__
    report["cuda"] = torch.cuda.is_available()
    if report["cuda"]:
        report["gpu"] = torch.cuda.get_device_name(0)
        # 3-second GPU sanity: real forward+backward on a tiny matmul
        x = torch.randn(64, 64, device="cuda", requires_grad=True)
        w = torch.randn(64, 64, device="cuda", requires_grad=True)
        y = (x @ w).sum()
        y.backward()
        report["gpu_math_ok"] = bool(x.grad is not None and w.grad is not None)
except Exception as e:                       # noqa: BLE001
    report["torch_error"] = f"{type(e).__name__}: {str(e)[:120]}"

# ---- marker files in every plausible output location ----
markers = []
for d in ("/content/output", os.path.abspath("output"),
          os.environ.get("OUTPUT_DIR", "/tmp/nope"), "/tmp/output"):
    try:
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "zgpu_probe_marker.json")
        with open(p, "w") as f:
            json.dump({"probe_seen_at_dir": d}, f)
        markers.append(d)
    except Exception as e:                   # noqa: BLE001
        markers.append(f"{d}: UNWRITABLE {type(e).__name__}")
report["writable_dirs"] = markers

# ---- self-report: one JSON line (if stdout reaches console.log, we win) ----
print("ZGPU_PROBE_RESULT " + json.dumps(report), flush=True)
print("ZGPU_PROBE_DONE", flush=True)
