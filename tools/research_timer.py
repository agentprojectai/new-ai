#!/usr/bin/env python3
"""Publish an editable GitHub PR comment tracking an eight-hour research timer.

The process makes one comment-creation call and then updates that same
comment every 30 minutes. It does not poll CI or commit timer spam to the
repository. The timer records elapsed research time, not a claim of
uninterrupted model execution.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "research", "timer.json")
STATE = "/tmp/research_timer_state.json"
MARKER = "AUTONOMOUS_RESEARCH_TIMER"
REPO = os.environ.get("RESEARCH_REPO", "agentprojectai/new-ai")
UPDATE_SECONDS = 30 * 60


def gh(*args, input_text=None):
    return subprocess.run(["gh", "api", *args], input=input_text,
                          capture_output=True, text=True, timeout=60)


def current_pr():
    r = subprocess.run(["gh", "pr", "view", "--json", "number", "--jq",
                        ".number"], cwd=ROOT, capture_output=True, text=True,
                       timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"cannot identify current PR: {r.stderr.strip()}")
    return r.stdout.strip()


def load_config():
    with open(CONFIG) as f:
        cfg = json.load(f)
    started = datetime.fromisoformat(cfg["started_utc"].replace("Z", "+00:00"))
    return cfg, started


def elapsed_text(started, duration_hours):
    now = datetime.now(timezone.utc)
    elapsed = max(0.0, (now - started).total_seconds())
    total = duration_hours * 3600
    remaining = max(0.0, total - elapsed)
    def clock(seconds):
        seconds = int(seconds)
        return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"
    return elapsed, total, clock(elapsed), clock(remaining)


def body(cfg, started, status="running"):
    elapsed, total, clock, remaining = elapsed_text(started, cfg["duration_hours"])
    return "\n".join([
        MARKER,
        f"Project: {cfg['project']}",
        f"Started: {started.isoformat().replace('+00:00', 'Z')}",
        f"Elapsed: {clock} / {int(total // 3600):02d}:00:00; remaining {remaining}",
        f"Phase: {cfg['phase']}; iterative tests deferred",
        f"Status: {status} — GitHub checkpoints, not a guarantee of uninterrupted execution.",
    ])


def save_state(comment_id):
    with open(STATE, "w") as f:
        json.dump({"comment_id": comment_id}, f)


def load_state():
    try:
        with open(STATE) as f:
            return json.load(f).get("comment_id")
    except Exception:
        return None


def find_or_create_comment(pr, text):
    comment_id = load_state()
    if comment_id:
        return comment_id
    # Reuse a prior timer comment if the background process was restarted.
    r = gh("repos", f"{REPO}/issues/{pr}/comments", "--paginate")
    if r.returncode == 0:
        try:
            comments = json.loads(r.stdout)
            matches = [c for c in comments if MARKER in (c.get("body") or "")]
            if matches:
                comment_id = matches[-1]["id"]
                save_state(comment_id)
                return comment_id
        except Exception:
            pass
    r = gh("repos", f"{REPO}/issues/{pr}/comments", "-X", "POST",
           "-f", f"body={text}", "--jq", ".id")
    if r.returncode != 0:
        raise RuntimeError(f"cannot create timer comment: {r.stderr.strip()}")
    comment_id = r.stdout.strip()
    save_state(comment_id)
    return comment_id


def publish(pr, cfg, started, status="running"):
    text = body(cfg, started, status)
    comment_id = find_or_create_comment(pr, text)
    r = gh("repos", f"{REPO}/issues/comments/{comment_id}", "-X", "PATCH",
           "-f", f"body={text}")
    if r.returncode != 0:
        raise RuntimeError(f"cannot update timer comment: {r.stderr.strip()}")
    print(f"published timer comment {comment_id}: {text.splitlines()[3]}", flush=True)


def main():
    cfg, started = load_config()
    pr = current_pr()
    publish(pr, cfg, started)
    duration = cfg["duration_hours"] * 3600
    deadline = time.monotonic() + duration
    while time.monotonic() < deadline:
        time.sleep(min(UPDATE_SECONDS, max(1, deadline - time.monotonic())))
        if time.monotonic() >= deadline:
            break
        try:
            publish(pr, cfg, started)
        except Exception as e:
            print(f"timer update failed; will retry next interval: {e}", flush=True)
    try:
        publish(pr, cfg, started, "complete")
    except Exception as e:
        print(f"final timer update failed: {e}", flush=True)
    print("research timer complete", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"research timer failed: {e}", file=sys.stderr, flush=True)
        raise
