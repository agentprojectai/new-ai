#!/usr/bin/env python3
"""Probe CPU, ARM ISA features, caches, memory, compilers, and Python environment."""

import json
import os
import platform
import shutil
import subprocess
import sys
import time


def run_cmd(cmd: str) -> str:
    try:
        out = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, timeout=15)
        return out.decode("utf-8", errors="replace").strip()
    except Exception as e:
        return f"<error: {e}>"


def main() -> None:
    t0 = time.time()
    info = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runner_name": os.environ.get("RUNNER_LABEL", "unknown"),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python_version": sys.version,
        "compilers": {},
    }

    for tool in ["gcc", "g++", "clang", "clang++", "cmake", "make", "ninja"]:
        path = shutil.which(tool)
        if path:
            ver = run_cmd(f"{tool} --version | head -n 1")
            info["compilers"][tool] = {"path": path, "version": ver}

    if platform.system() == "Linux":
        info["lscpu"] = run_cmd("lscpu")
        info["cpuinfo_head"] = run_cmd("head -n 40 /proc/cpuinfo")
        info["meminfo"] = run_cmd("free -h")
        info["cache_info"] = run_cmd(
            "for f in /sys/devices/system/cpu/cpu0/cache/index*/{level,type,size}; do "
            "[ -f \"$f\" ] && printf '%s=%s ' \"$f\" \"$(cat $f)\"; done"
        )
    elif platform.system() == "Darwin":
        info["sysctl_cpu"] = run_cmd(
            "sysctl -a | grep -E 'machdep.cpu|hw.ncpu|hw.physicalcpu|hw.logicalcpu|hw.memsize|hw.l1|hw.l2|hw.l3|hw.optional.arm' | head -n 80"
        )

    info["disk"] = run_cmd("df -h .")
    info["probe_seconds"] = round(time.time() - t0, 3)

    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out_dir, exist_ok=True)
    label = info["runner_name"].replace("/", "_")
    json_path = os.path.join(out_dir, f"probe_{label}.json")
    with open(json_path, "w") as f:
        json.dump(info, f, indent=2)

    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
