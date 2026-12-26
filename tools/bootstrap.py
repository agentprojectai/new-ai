#!/usr/bin/env python3
"""Session bootstrap — eliminates the first-minutes recovery waste.

Run this FIRST in every session (or after any long gap). It:
  1. Reconciles git: the workspace snapshot resets HEAD and drops pip
     packages between turns. If local HEAD != origin/<branch> and the
     tree is clean -> hard reset to origin. Untracked artifact dirs
     (evo_runs/, results/, r4_analysis/) are recovered: committed and
     pushed so they are never lost again. Tracked modifications are
     reported, not touched (may be in-flight work).
  2. Restores python packages (torch/numpy/matplotlib) if missing.
  3. Reports channel state: current job.json run_id, live status.json
     for recent GPU runs (results/<run_id>/status.json), last zerogpu
     result date, and whether a fresh ZeroGPU/Colab dispatch is due.
  4. Prints next-actions.

Exit code 0 always — this is a report tool, never a failure.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys

BRANCH = os.environ.get("ARENA_BRANCH", "arena/b0179e31-new-ai")
REPO = "agentprojectai/new-ai"
ARTIFACT_DIRS = ("evo_runs/", "results/", "r4_analysis/", "work/")
PKG = ["torch", "numpy", "matplotlib"]


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                          **kw)


def git_reconcile():
    print("== git ==")
    r = sh("git fetch origin " + BRANCH)
    if r.returncode != 0:
        print(f"  FETCH FAILED: {r.stderr.strip()[:200]}")
        return False
    head = sh("git rev-parse HEAD").stdout.strip()
    remote = sh(f"git rev-parse origin/{BRANCH}").stdout.strip()
    status = sh("git status --porcelain").stdout.splitlines()
    untracked_artifacts = [l[3:] for l in status if l.startswith("?? ")
                           and l[3:].startswith(ARTIFACT_DIRS)]
    modified = [l[3:] for l in status if l.startswith(" M ")
                or l.startswith("M  ")]
    if head != remote:
        if not modified:
            # is HEAD an ancestor of origin (just behind)? -> reset.
            # diverged (local commits)? -> rebase to PRESERVE them.
            ancestor = sh(f"git merge-base --is-ancestor HEAD "
                          f"origin/{BRANCH}")
            if ancestor.returncode == 0:
                sh(f"git reset --hard origin/{BRANCH}")
                print(f"  HEAD was behind origin — fast-forwarded to "
                      f"{remote[:7]}")
            else:
                rb = sh(f"git rebase origin/{BRANCH}")
                if rb.returncode == 0:
                    print(f"  diverged — local commits rebased onto "
                          f"origin")
                else:
                    sh(f"git rebase --abort")
                    sh(f"git reset --hard origin/{BRANCH}")
                    print(f"  diverged + rebase conflicted — reset to "
                          f"origin (local commits lost, see reflog)")
        else:
            print(f"  HEAD stale BUT {len(modified)} tracked files "
                  f"modified — NOT resetting (in-flight work): "
                  f"{modified[:4]}")
    # recover untracked artifacts: commit + push
    if untracked_artifacts:
        sh("git add -f " + " ".join(f'"{p}"' for p in untracked_artifacts))
        c = sh('git -c user.email=agent@arena.ai -c user.name="Arena Agent" '
               'commit -q -m "bootstrap: recover untracked run artifacts"')
        if c.returncode == 0:
            for attempt in range(3):
                p = sh(f"git push origin {BRANCH}")
                if p.returncode == 0:
                    print(f"  recovered {len(untracked_artifacts)} untracked "
                          f"artifact paths (committed+pushed)")
                    break
                sh(f"git fetch origin {BRANCH} && git reset --soft "
                   f"origin/{BRANCH} && git -c user.email=agent@arena.ai "
                   '-c user.name="Arena Agent" commit -q -m '
                   '"bootstrap: recover untracked run artifacts"')
        head = sh("git rev-parse HEAD").stdout.strip()
    if head == remote and not modified and not untracked_artifacts:
        print(f"  clean & synced at {head[:7]}")
    if modified:
        print(f"  tracked modifications present (left untouched): "
              f"{modified[:5]}")
    return True


def pip_restore():
    print("== packages ==")
    missing = []
    for m in PKG:
        r = sh(f"python3 -c 'import {m}'")
        if r.returncode != 0:
            missing.append(m)
    if missing:
        print(f"  installing {missing} (snapshot wiped packages)...")
        r = sh("pip install --break-system-packages -q " + " ".join(missing),
               timeout=600)
        ok = all(sh(f"python3 -c 'import {m}'").returncode == 0
                 for m in PKG)
        print(f"  install {'OK' if ok else 'INCOMPLETE'}")
    else:
        print("  all present")


def remote_file(run_id, name):
    """Return decoded contents of results/<run_id>/<name>, or None."""
    r = sh(f"gh api repos/{REPO}/contents/results/{run_id}/{name} "
           "--jq .content")
    if r.returncode != 0 or not r.stdout.strip():
        return None
    try:
        return base64.b64decode(r.stdout).decode(errors="replace")
    except Exception:
        return None


def channel_state():
    print("== channels ==")
    job = {}
    try:
        job = json.load(open("job.json"))
        print(f"  job.json run_id={job.get('run_id')} "
              f"backend={job.get('backend', 'colab')} "
              f"script={job.get('script')}")
    except Exception as e:
        print(f"  job.json unreadable: {e}")
    # The GPU dispatcher publishes both files while a run is active.
    run_id = job.get("run_id")
    if run_id:
        status_text = remote_file(run_id, "status.json")
        log_text = remote_file(run_id, "live.log")
        if status_text:
            try:
                st = json.loads(status_text)
                print(f"  LIVE {run_id}: status={st.get('status')} "
                      f"stage={st.get('stage')} "
                      f"elapsed={st.get('elapsed_seconds')}s "
                      f"exit={st.get('exit_code')}")
                if st.get("error_summary"):
                    print(f"    error: {st['error_summary']}")
            except Exception:
                print(f"  LIVE {run_id}: status.json present but unparsable")
        else:
            print(f"  no live status.json for {run_id} yet")
        if log_text:
            lines = log_text.splitlines()
            print(f"  live.log: {len(lines)} lines; tail: "
                  + " | ".join(lines[-4:]))
        else:
            print(f"  no live.log for {run_id} yet")
    # last zerogpu date -> is a new daily budget available?
    r = subprocess.run(
        ["gh", "api", f"repos/{REPO}/commits?path=results&per_page=10"],
        capture_output=True, text=True)
    try:
        commits = json.loads(r.stdout)
    except Exception:
        commits = []
    for commit in commits:
        message = commit.get("commit", {}).get("message", "")
        if "zerogpu" in message.lower():
            date = commit.get("commit", {}).get("author", {}).get("date", "")
            print(f"  last zerogpu activity: {date} — "
                  f"{message.splitlines()[0] if message else ''}")
            break


def main():
    print(f"[bootstrap] {sys.argv[0] if sys.argv else ''} "
          f"branch={BRANCH}")
    git_reconcile()
    pip_restore()
    channel_state()
    print("== next actions ==")
    print("  - ARM rapid rounds: dispatch via cpu-arm.yml (vary --seed-base)")
    print("  - zerogpu: if a new day, run evo/zgpu_probe.py payload first")
    print("  - colab: keep ONE job.json edit per run; CPU-prep everything")
    print("  - designated burst genome: results/evo-arm-r7/"
          "champion_isl7_r7.json (cross-validated)")


if __name__ == "__main__":
    main()
