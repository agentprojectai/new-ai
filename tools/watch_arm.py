#!/usr/bin/env python3
"""Background ARM-round watcher with dirty-tree-safe artifact recovery.

Usage: python3 tools/watch_arm.py <run_id> <run_tag> [--once]

Polls the workflow intermittently, downloads island artifacts directly
from GitHub Actions, and writes evo_runs/<tag>/WATCH_SUMMARY.md. It never
hard-resets a dirty workspace: local work is preserved and missing
artifacts are copied without overwriting existing files.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

BRANCH = os.environ.get("ARENA_BRANCH", "arena/b0179e31-new-ai")
REPO = "agentprojectai/new-ai"


def run(cmd, timeout=180):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def download_artifacts(run_id, pattern):
    tmp = tempfile.mkdtemp(prefix="watch-arm-")
    r = run(["gh", "run", "download", run_id, "--repo", REPO,
             "-D", tmp, "--pattern", pattern])
    if r.returncode != 0:
        shutil.rmtree(tmp, ignore_errors=True)
        return None
    return tmp


def copy_missing(src, dst):
    """Copy files only where dst has no file; never clobber local work."""
    copied = 0
    for root, _, files in os.walk(src):
        rel = os.path.relpath(root, src)
        target_root = dst if rel == "." else os.path.join(dst, rel)
        os.makedirs(target_root, exist_ok=True)
        for name in files:
            source = os.path.join(root, name)
            target = os.path.join(target_root, name)
            if not os.path.exists(target):
                shutil.copy2(source, target)
                copied += 1
    return copied


def recover_artifacts(run_id, tag):
    total = 0
    metric_roots = []
    for pattern in ("island_*", "merge_crown"):
        tmp = download_artifacts(run_id, pattern)
        if not tmp:
            continue
        metric_roots.append(tmp)
        for src in glob.glob(os.path.join(tmp, "*")):
            if not os.path.isdir(src):
                continue
            name = os.path.basename(src)
            if pattern == "island_*" and not name.startswith("island_"):
                continue
            if pattern == "merge_crown" and name != "merge_crown":
                # gh may nest the artifact under its name; handle both.
                pass
            dst = os.path.join("evo_runs", tag,
                               "champion" if pattern == "merge_crown" else name)
            total += copy_missing(src, dst)
        shutil.rmtree(tmp, ignore_errors=True)
    if total:
        print(f"  recovered {total} artifact files without clobbering", flush=True)
    return metric_roots


def read_metrics(roots, tag):
    paths = []
    for root in roots or []:
        paths.extend(glob.glob(os.path.join(root, "island_*", "metrics.json")))
    if not paths:
        paths = glob.glob(os.path.join("evo_runs", tag, "island_*", "metrics.json"))
    rows = []
    for path in sorted(paths):
        try:
            m = json.load(open(path))
            if m.get("status") == "ok":
                rows.append(m)
        except Exception:
            pass
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("tag")
    ap.add_argument("--once", action="store_true",
                    help="skip workflow polling and recover immediately")
    ap.add_argument("--interval", type=int, default=300,
                    help="seconds between workflow status polls")
    args = ap.parse_args()
    run_id, tag = args.run_id, args.tag
    print(f"[watch_arm] run={run_id} tag={tag}", flush=True)
    if not args.once:
        while True:
            r = run(["gh", "run", "view", run_id, "--repo", REPO,
                     "--json", "status,conclusion"])
            try:
                info = json.loads(r.stdout)
                out = f"{info.get('status')}:{info.get('conclusion') or ''}"
            except Exception:
                out = r.stdout.strip() or "unknown"
            print(f"  {time.strftime('%H:%M:%S')} {out}", flush=True)
            if out.startswith("completed"):
                break
            time.sleep(args.interval)
    print("[watch_arm] completed — recovering artifacts", flush=True)

    # If the workspace is clean, fast-forward to pick up a successful
    # merge commit too. A dirty tree is left completely untouched.
    run(["git", "fetch", "origin", BRANCH])
    local = run(["git", "rev-parse", "HEAD"]).stdout.strip()
    remote = run(["git", "rev-parse", f"origin/{BRANCH}"]).stdout.strip()
    if local != remote and not run(["git", "status", "--porcelain"]).stdout.strip():
        ff = run(["git", "merge", "--ff-only", f"origin/{BRANCH}"])
        if ff.returncode == 0:
            print("  fast-forwarded clean workspace", flush=True)
        else:
            print("  workspace diverged; using artifacts only", flush=True)

    metric_roots = recover_artifacts(run_id, tag)
    rows = read_metrics(metric_roots, tag)
    lines = [f"# WATCH {tag} (run {run_id})"]
    if rows:
        import statistics
        top = sorted(rows, key=lambda x: -x.get("champion_rescore_mean", 0))[:3]
        for m in top:
            lines.append(
                f"- isl{m['island']}: rescore={m.get('champion_rescore_mean', 0):.3f} "
                f"acc={m.get('best_acc', 0):.3f} params={m.get('champion_params')} "
                f"cells={m.get('cells')}")
        lines.append(f"- mean best_acc: "
                     f"{statistics.mean([m['best_acc'] for m in rows]):.3f} "
                     f"({len(rows)}/20 ok)")
    else:
        lines.append("- no island metrics found in artifacts or branch")
    crown_path = os.path.join("evo_runs", tag, "champion", "metrics.json")
    try:
        d = json.load(open(crown_path))
        lines.append(f"- MERGE CROWN: rescore={d.get('rescore_mean')} "
                     f"params={d['profile']['params']} "
                     f"crossval={d.get('crossval_mean')} robust={d.get('robust')}")
    except Exception:
        lines.append("- merge crown: pending (island artifacts are preserved)")
    os.makedirs(os.path.join("evo_runs", tag), exist_ok=True)
    with open(os.path.join("evo_runs", tag, "WATCH_SUMMARY.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines), flush=True)
    print("[watch_arm] done", flush=True)


if __name__ == "__main__":
    main()
