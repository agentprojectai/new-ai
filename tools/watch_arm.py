#!/usr/bin/env python3
"""Watch an ARM round in the background; never babysit from the REPL.

Usage: python3 tools/watch_arm.py <run_id> <run_tag>
Polls `gh run view` every 90s until the workflow completes, then pulls
the results branch and writes evo_runs/<tag>/WATCH_SUMMARY.md with the
top islands + merge crown. Designed to run under start_process: the
main agent polls its output intermittently instead of sleeping.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

BRANCH = os.environ.get("ARENA_BRANCH", "arena/b0179e31-new-ai")
REPO = "agentprojectai/new-ai"


def sh(cmd, timeout=60):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                          timeout=timeout)


def main():
    run_id, tag = sys.argv[1], sys.argv[2]
    print(f"[watch_arm] run={run_id} tag={tag}", flush=True)
    while True:
        r = sh(f"gh run view {run_id} --repo {REPO} --json status,conclusion "
               "--jq '.status+\":\"+(.conclusion//\"\")'")
        out = r.stdout.strip() or "unknown"
        print(f"  {time.strftime('%H:%M:%S')} {out}", flush=True)
        if out.startswith("completed"):
            break
        time.sleep(90)
    print("[watch_arm] completed — pulling results", flush=True)
    sh(f"git fetch origin {BRANCH}")
    local = sh("git rev-parse HEAD").stdout.strip()
    remote = sh(f"git rev-parse origin/{BRANCH}").stdout.strip()
    if local != remote:
        st = sh("git status --porcelain").stdout.strip()
        if not st:
            sh(f"git reset --hard origin/{BRANCH}")
        else:
            print("  tree dirty — skip reset; results may not be local",
                  flush=True)
    lines = [f"# WATCH {tag} (run {run_id})"]
    ok = []
    for fp in sorted(__import__("glob").glob(
            f"evo_runs/{tag}/island_*/metrics.json")):
        try:
            m = json.load(open(fp))
            if m.get("status") == "ok":
                ok.append(m)
        except Exception:
            pass
    if ok:
        import statistics
        top = sorted(ok, key=lambda x: -x.get("champion_rescore_mean", 0))[:3]
        for m in top:
            lines.append(
                f"- isl{m['island']}: rescore={m.get('champion_rescore_mean',0):.3f} "
                f"acc={m.get('best_acc',0):.3f} params={m.get('champion_params')} "
                f"cells={m.get('cells')}")
        lines.append(f"- mean best_acc: "
                     f"{statistics.mean([m['best_acc'] for m in ok]):.3f} "
                     f"({len(ok)}/20 ok)")
        try:
            d = json.load(open(f"evo_runs/{tag}/champion/metrics.json"))
            lines.append(f"- MERGE CROWN: rescore={d.get('rescore_mean')} "
                         f"params={d['profile']['params']}")
        except Exception:
            lines.append("- merge crown: pending")
    else:
        lines.append("- no island metrics found on branch")
    os.makedirs(f"evo_runs/{tag}", exist_ok=True)
    open(f"evo_runs/{tag}/WATCH_SUMMARY.md", "w").write("\n".join(lines))
    print("\n".join(lines), flush=True)
    print("[watch_arm] done", flush=True)


if __name__ == "__main__":
    main()
