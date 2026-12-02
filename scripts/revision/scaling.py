"""Parallel-scaling benchmark: how many concurrent training processes does this runtime
sustain? (Perfect scaling across vCPUs is NOT assumed: Colab vCPUs are hyper-threads.)

    python scripts/revision/scaling.py --workers 1,2,4,8 --method nashgat --backend cityflow \
        --episodes 3 --out <dir>/scaling.json

For each k, k identical training processes (scripts/revision/benchmark.py --no-br, one
torch thread each) start together. Reported per k: median per-episode wall time inside the
processes, total wall time, throughput (training episodes per hour for the whole machine)
and parallel efficiency = throughput_k / (k * throughput_1). The worker count for a
campaign is the k with the highest throughput (ties: the smaller k).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import atomic_json  # noqa: E402


def cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", default="1,2,4,8")
    ap.add_argument("--method", default="nashgat")
    ap.add_argument("--backend", default="cityflow")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    rep = {"method": a.method, "backend": a.backend, "episodes_per_process": a.episodes,
           "cpu_count": os.cpu_count(), "affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
           "cpu_model": cpu_model(), "python": platform.python_version(), "levels": []}
    with tempfile.TemporaryDirectory() as td:
        for k in [int(x) for x in a.workers.split(",")]:
            outs = [Path(td) / f"k{k}_{i}.json" for i in range(k)]
            t0 = time.perf_counter()
            procs = [subprocess.Popen([sys.executable, "scripts/revision/benchmark.py", "--backend", a.backend,
                                       "--methods", a.method, "--episodes", str(a.episodes), "--no-br",
                                       "--out", str(o)], cwd=ROOT, env=env, stdout=subprocess.DEVNULL)
                     for o in outs]
            rcs = [p.wait() for p in procs]
            wall = time.perf_counter() - t0
            if any(rcs):
                rep["levels"].append({"k": k, "error": f"return codes {rcs}"})
                continue
            per_ep = [json.loads(o.read_text())["methods"][a.method]["wall_s"] for o in outs]
            sim = [json.loads(o.read_text())["methods"][a.method]["sim_s"] for o in outs]
            per_ep_sorted = sorted(per_ep)
            row = {"k": k, "total_wall_s": wall, "median_episode_wall_s": per_ep_sorted[len(per_ep) // 2],
                   "max_episode_wall_s": max(per_ep), "median_episode_sim_s": sorted(sim)[len(sim) // 2],
                   # steady-state throughput from the in-process episode times (excludes start-up)
                   "episodes_per_hour": sum(3600.0 / x for x in per_ep)}
            rep["levels"].append(row)
            print(json.dumps(row), flush=True)
    ok = [r for r in rep["levels"] if "error" not in r]
    if ok:
        base = next((r for r in ok if r["k"] == 1), None)
        for r in ok:
            r["parallel_efficiency"] = r["episodes_per_hour"] / (r["k"] * base["episodes_per_hour"]) if base else None
        top = max(r["episodes_per_hour"] for r in ok)
        # the smallest k within 5 % of the best throughput (fewer processes = fewer interrupted jobs)
        rep["recommended_workers"] = min(r["k"] for r in ok if r["episodes_per_hour"] >= 0.95 * top)
    atomic_json(rep, Path(a.out))
    print("recommended workers:", rep.get("recommended_workers"))


if __name__ == "__main__":
    main()
