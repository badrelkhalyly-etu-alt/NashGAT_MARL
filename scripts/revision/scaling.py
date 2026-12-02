"""Parallel-scaling benchmark: how many concurrent training processes does this runtime
sustain? (Perfect scaling across vCPUs is NOT assumed: Colab vCPUs are hyper-threads.)

    python scripts/revision/scaling.py --workers 1,2,4,8 --method nashgat --backend cityflow \
        --episodes 3 --out <dir>/scaling.json

For each k, k identical training processes (scripts/revision/benchmark.py --no-br, one
torch thread each) start together. Reported per k: median per-episode wall time inside the
processes, total wall time and two throughputs (training episodes per hour, whole machine):
  * steady state: sum over processes of 3600 / median in-process episode time (excludes
    interpreter start-up, data loading and model construction);
  * end to end: k * episodes / total wall time (includes start-up; conservative).
Parallel efficiency is computed for both. With --repeats R the levels are measured R times
in a random order per repeat (seeded), so a transient slowdown of the shared VM does not
always hit the same level; medians, minima and maxima over repeats are reported. The worker
count is the smallest k whose MEDIAN END-TO-END throughput is within 5 % of the best.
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
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--order-seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import random
    import statistics
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    rep = {"method": a.method, "backend": a.backend, "episodes_per_process": a.episodes,
           "cpu_count": os.cpu_count(), "affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
           "cpu_model": cpu_model(), "python": platform.python_version(), "repeats": a.repeats, "levels": [],
           "runs": []}
    ks = [int(x) for x in a.workers.split(",")]
    order_rng = random.Random(a.order_seed)
    schedule = []
    for r in range(a.repeats):
        order = list(ks)
        if a.repeats > 1:
            order_rng.shuffle(order)
        schedule += [(r, k) for k in order]
    with tempfile.TemporaryDirectory() as td:
        for rep_i, k in schedule:
            outs = [Path(td) / f"r{rep_i}_k{k}_{i}.json" for i in range(k)]
            t0 = time.perf_counter()
            procs = [subprocess.Popen([sys.executable, "scripts/revision/benchmark.py", "--backend", a.backend,
                                       "--methods", a.method, "--episodes", str(a.episodes), "--no-br",
                                       "--out", str(o)], cwd=ROOT, env=env, stdout=subprocess.DEVNULL)
                     for o in outs]
            rcs = [p.wait() for p in procs]
            wall = time.perf_counter() - t0
            if any(rcs):
                rep["runs"].append({"repeat": rep_i, "k": k, "error": f"return codes {rcs}"})
                continue
            per_ep = [json.loads(o.read_text())["methods"][a.method]["wall_s"] for o in outs]
            sim = [json.loads(o.read_text())["methods"][a.method]["sim_s"] for o in outs]
            per_ep_sorted = sorted(per_ep)
            row = {"repeat": rep_i, "k": k, "total_wall_s": wall,
                   "episodes_per_hour_end_to_end": k * a.episodes * 3600.0 / wall, "median_episode_wall_s": per_ep_sorted[len(per_ep) // 2],
                   "max_episode_wall_s": max(per_ep), "median_episode_sim_s": sorted(sim)[len(sim) // 2],
                   # steady-state throughput from the in-process episode times (excludes start-up)
                   "episodes_per_hour": sum(3600.0 / x for x in per_ep)}
            rep["runs"].append(row)
            print(json.dumps(row), flush=True)
    ok = [r for r in rep["runs"] if "error" not in r]
    for k in ks:
        rows = [r for r in ok if r["k"] == k]
        if not rows:
            rep["levels"].append({"k": k, "error": "no successful repeat"})
            continue
        lev = {"k": k, "n_repeats": len(rows)}
        for key in ("episodes_per_hour", "episodes_per_hour_end_to_end", "median_episode_wall_s", "total_wall_s"):
            v = [r[key] for r in rows]
            lev[key] = statistics.median(v)
            lev[key + "_min"], lev[key + "_max"] = min(v), max(v)
        rep["levels"].append(lev)
    good = [lv for lv in rep["levels"] if "error" not in lv]
    if good:
        base = next((lv for lv in good if lv["k"] == 1), None)
        for lv in good:
            for key in ("episodes_per_hour", "episodes_per_hour_end_to_end"):
                lv[key.replace("episodes_per_hour", "parallel_efficiency")] = (
                    lv[key] / (lv["k"] * base[key]) if base else None)
        top = max(lv["episodes_per_hour_end_to_end"] for lv in good)
        # smallest k within 5 % of the best median end-to-end throughput (fewer processes = fewer interrupted jobs)
        rep["recommended_workers"] = min(lv["k"] for lv in good if lv["episodes_per_hour_end_to_end"] >= 0.95 * top)
    atomic_json(rep, Path(a.out))
    print("recommended workers:", rep.get("recommended_workers"))


if __name__ == "__main__":
    main()
