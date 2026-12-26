#!/usr/bin/env python3
"""Background monitor for the GPU dispatcher's results/<run_id>/ files.

Usage:
  python3 tools/watch_gpu.py <run_id> --interval 120
  python3 tools/watch_gpu.py <run_id> --once

The dispatcher publishes status.json and live.log while running. This
watcher prints changes and exits on terminal status; final console.log
is fetched when available. It deliberately runs as a background process,
not as a foreground sleep loop in the agent.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import time

REPO = "agentprojectai/new-ai"


def fetch(run_id, name):
    r = subprocess.run(
        ["gh", "api", f"repos/{REPO}/contents/results/{run_id}/{name}",
         "--jq", ".content"], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        return None
    try:
        return base64.b64decode(r.stdout).decode(errors="replace")
    except Exception:
        return None


def save(run_id, name, text):
    directory = f"/tmp/gpu-watch-{run_id}"
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, name)
    with open(path, "w") as f:
        f.write(text)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--interval", type=int, default=120)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=180)
    args = ap.parse_args()
    started = time.monotonic()
    last_log = None
    print(f"[watch_gpu] {args.run_id} interval={args.interval}s", flush=True)
    while True:
        status_text = fetch(args.run_id, "status.json")
        log_text = fetch(args.run_id, "live.log")
        if status_text:
            try:
                st = json.loads(status_text)
                print(f"  {time.strftime('%H:%M:%S')} status={st.get('status')} "
                      f"stage={st.get('stage')} "
                      f"elapsed={st.get('elapsed_seconds')}s "
                      f"exit={st.get('exit_code')}", flush=True)
                if st.get("error_summary"):
                    print(f"  error: {st['error_summary']}", flush=True)
                save(args.run_id, "status.json", status_text)
                if st.get("status") in {"succeeded", "failed", "done"}:
                    console = fetch(args.run_id, "console.log")
                    if console:
                        path = save(args.run_id, "console.log", console)
                        print(f"  final console.log: {path}", flush=True)
                    return
            except Exception as e:
                print(f"  status.json unparsable: {e}", flush=True)
        else:
            print(f"  {time.strftime('%H:%M:%S')} waiting for status.json",
                  flush=True)
        if log_text and log_text != last_log:
            last_log = log_text
            save(args.run_id, "live.log", log_text)
            tail = log_text.splitlines()[-12:]
            print("  live.log tail:\n" + "\n".join(tail), flush=True)
        if args.once or (time.monotonic() - started) / 60 > args.max_minutes:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
