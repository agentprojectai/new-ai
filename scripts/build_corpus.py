"""Assemble the raw training corpus from external text sources.

Sources: Project Gutenberg (via sobalgi/NLU1 mirror), Brown corpus (idem),
Shakespeare (karpathy/char-rnn), Plato's Republic. NO benchmark evaluation
item is included — test data never enters training.
"""
import glob
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "work", "deps")
OUT = os.path.join(ROOT, "work", "corpus", "raw.txt")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

files = [
    os.path.join(D, "char-rnn-master/data/tinyshakespeare/input.txt"),
    os.path.join(D, "plato/republic.txt"),
]
files += sorted(glob.glob(os.path.join(D, "nlu1/brown/*")))
files += sorted(glob.glob(os.path.join(D, "nlu1/gutenberg/*.txt")))

n = 0
with open(OUT, "w", encoding="utf-8") as out:
    for f in files:
        if not os.path.isfile(f):
            continue
        if f.endswith("CONTENTS") or f.endswith(".zip"):
            continue
        try:
            t = open(f, encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        if len(t) < 1000:
            continue
        out.write(t + "\n\n")
        n += 1
size = os.path.getsize(OUT)
print(f"corpus files={n} bytes={size}")
if n < 4 or size < 1_000_000:
    print("FATAL: corpus build found too few source files", file=os.sys.stderr)
    raise SystemExit(1)
