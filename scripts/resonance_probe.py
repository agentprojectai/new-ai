#!/usr/bin/env python3
"""C23 resonance probe: is val-loss oscillation locked to the data-epoch
cadence? Reads step/val pairs from training logs, reports periodogram
power at the epoch frequency vs neighbors. No prior-art barrier (diagnosis).
"""
import re, sys, math

def parse(path):
    pts = []
    for line in open(path, errors="ignore"):
        m = re.match(r"step\s+(\d+)\s+train\s+([\d.]+)\s+val\s+([\d.]+)", line)
        if m:
            pts.append((int(m.group(1)), float(m.group(3))))
    return pts

def periodogram(vals, label):
    n = len(vals)
    if n < 8:
        print(f"{label}: only {n} val points — need >=8")
        return
    mean = sum(vals) / n
    x = [v - mean for v in vals]
    # assume uniform sampling (val every 50 steps) — report top periods in steps
    out = []
    for k in range(2, n // 2 + 1):
        re_ = sum(x[t] * math.cos(2 * math.pi * k * t / n) for t in range(n))
        im_ = sum(x[t] * math.sin(2 * math.pi * k * t / n) for t in range(n))
        p = (re_ ** 2 + im_ ** 2) / n
        period_pts = n / k          # period in SAMPLES
        out.append((p, period_pts))
    out.sort(reverse=True)
    print(f"{label}: n={n} pts, top periods (samples->steps assuming 50/pt):")
    for p, pp in out[:4]:
        print(f"   power={p:8.3f}  period={pp:.1f} samples = {pp*50:.0f} steps")

if __name__ == "__main__":
    for path in sys.argv[1:]:
        pts = parse(path)
        if not pts:
            print(f"{path}: no points"); continue
        steps = [s for s, _ in pts]
        vals = [v for _, v in pts]
        stride = (steps[-1] - steps[0]) / max(len(steps) - 1, 1)
        print(f"== {path}  steps {steps[0]}..{steps[-1]}  stride~{stride:.0f}  "
              f"epoch(4.95M/B4x512)~2417 steps")
        periodogram(vals, path.split("/")[-1])
