"""Assemble the raw training corpus from external text sources.

Sources: Project Gutenberg (via sobalgi/NLU1 mirror), Brown corpus (idem),
Shakespeare (karpathy/char-rnn), Plato's Republic. NO benchmark evaluation
item is included — test data never enters training.
"""
import glob
import os

OUT = "/home/user/new-ai/work/corpus/raw.txt"
os.makedirs(os.path.dirname(OUT), exist_ok=True)

files = [
    "/home/user/new-ai/work/deps/char-rnn-master/data/tinyshakespeare/input.txt",
    "/home/user/new-ai/work/deps/plato/republic.txt",
]
files += sorted(glob.glob("/home/user/new-ai/work/deps/nlu1/brown/*"))
files += sorted(glob.glob("/home/user/new-ai/work/deps/nlu1/gutenberg/*.txt"))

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
print(f"corpus files={n} bytes={os.path.getsize(OUT)}")
