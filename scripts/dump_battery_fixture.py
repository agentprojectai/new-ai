"""Dump the exact battery protocol (items + selected demos) to a JSON
fixture so the TypeScript runtime can be diffed against the Python
ground truth, item by item. Scratch tooling for the PocketPal port."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eval.datasets import load_battery  # noqa: E402
from eval.run_battery import select_diverse_demos, GEN_TOKEN_CAP  # noqa: E402

out = {"tasks": [], "gen_token_cap": GEN_TOKEN_CAP}
for task in load_battery():
    items = task["items"]
    name = task["task"]
    if task["type"] == "gen" and name in ("gsm8k",):
        demos, scored = [], items
    elif task["type"] == "gen":
        demos = select_diverse_demos(items, k=5)
        scored = [it for it in items if it not in demos]
    else:
        demos, scored = [], items
    entry = {"task": name, "type": task["type"], "demos": demos,
             "scored": scored}
    out["tasks"].append(entry)

path = os.path.join(ROOT, "eval", "fixtures", "battery_fixture.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False)
print(f"wrote {path}: {len(out['tasks'])} tasks, "
      f"{sum(len(t['scored']) for t in out['tasks'])} scored items")
