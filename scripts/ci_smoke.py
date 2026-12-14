#!/usr/bin/env python3
"""Run the time-bounded ARM-friendly CI smoke test and save a full report."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "ci-logs"
MAX_TOTAL_SECONDS = 540  # workflow itself is capped at ten minutes


def main() -> int:
    LOG_DIR.mkdir(exist_ok=True)
    system = platform.system().lower().replace(" ", "-") or "unknown"
    machine = platform.machine().lower().replace(" ", "-") or "unknown"
    stem = f"{system}-{machine}"
    log_path = LOG_DIR / f"{stem}.log"
    report_path = LOG_DIR / f"{stem}.json"
    started = time.monotonic()
    report: dict[str, object] = {
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "python": sys.version,
        "python_executable": sys.executable,
        "status": "running",
        "commands": [],
    }
    all_output: list[str] = []

    def run(label: str, command: list[str], timeout: int = 300) -> str:
        if time.monotonic() - started > MAX_TOTAL_SECONDS:
            raise TimeoutError(f"CI smoke test exceeded {MAX_TOTAL_SECONDS}s budget")
        all_output.append(f"\n===== {label} =====\n$ {' '.join(command)}\n")
        command_started = time.monotonic()
        result = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=timeout, check=False)
        command_seconds = time.monotonic() - command_started
        all_output.append(result.stdout)
        report["commands"].append({"label": label, "returncode": result.returncode,
                                   "seconds": round(command_seconds, 6)})
        if result.returncode:
            raise RuntimeError(f"{label} failed with exit code {result.returncode}")
        return result.stdout.strip()

    try:
        all_output.append(f"PocketLM ARM/CPU smoke run\n{json.dumps(report, indent=2)}\n")
        run("unit tests", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"])
        with tempfile.TemporaryDirectory(prefix="pocketlm-ci-") as tmp:
            model_path = Path(tmp) / "pocketlm.json.gz"
            train_out = run("train", [sys.executable, "-m", "pocketlm", "train", "--out", str(model_path)])
            train_metrics = json.loads(train_out.splitlines()[-1])
            eval_out = run("evaluate", [sys.executable, "-m", "pocketlm", "evaluate", "--model", str(model_path)])
            eval_metrics = json.loads(eval_out.splitlines()[-1])
            sample = run("seeded generation", [sys.executable, "-m", "pocketlm", "sample", "--model",
                                                str(model_path), "--prompt", "a small language model",
                                                "--tokens", "24", "--seed", "7"])
            report["train"] = train_metrics
            report["evaluation"] = eval_metrics
            report["sample"] = sample
            report["generation_command_seconds"] = report["commands"][-1]["seconds"]
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        if report["elapsed_seconds"] > MAX_TOTAL_SECONDS:
            raise TimeoutError(f"CI smoke test exceeded {MAX_TOTAL_SECONDS}s budget")
        report["status"] = "passed"
    except Exception as exc:  # Save diagnostics before returning non-zero.
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        all_output.append(f"\nFAILED: {report['error']}\n")
    finally:
        all_output.append(f"\n===== JSON report =====\n{json.dumps(report, indent=2, sort_keys=True)}\n")
        log_path.write_text("".join(all_output), encoding="utf-8")
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("".join(all_output))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
