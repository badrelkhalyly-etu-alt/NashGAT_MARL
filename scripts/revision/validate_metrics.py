"""Validation of the harmonised traffic metrics (nashgat/envs/accounting.py) on both backends.

For every (backend, demand, controller) it runs one full episode and checks:
  1. vehicle conservation: generated = completed + in_network + entry_backlog, with
     in_network taken from the simulator's own counter (independent bookkeeping);
  2. every generated vehicle is accounted for at its scheduled departure (CityFlow ids);
  3. CityFlow: att_all (our per-vehicle reconstruction) == engine.get_average_travel_time();
  4. QueueSim: avg_wait_all (accumulated per second) == the legacy per-vehicle waiting time;
  5. CityFlow (--speed-check): sum_t #lane-waiting vehicles vs sum_t #running vehicles with
     speed < 0.1 m/s. The lane count omits vehicles halted inside intersection boxes, so it
     may be slightly lower; the relative gap is reported and must stay below 1 %;
  6. transformed demand (x1.3 with jitter) gives the SAME number of scheduled vehicles on
     both backends (the CityFlow backend used to ignore the transformation).
Writes a JSON report and exits with status 1 if a check fails.

    python scripts/revision/validate_metrics.py --out results/revision/validate_metrics.json [--speed-check]
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nashgat.envs.traffic_env import TrafficMAEnv, default_env_config  # noqa: E402
from nashgat.rule_based import _phase_pressures  # noqa: E402


def run(env: TrafficMAEnv, policy: str, speed_check: bool) -> dict:
    env.reset()
    k, halted_by_speed, halted_by_lane = 0, 0, 0
    while True:
        if policy == "fixed":
            act = np.full(env.n_agents, (k // 3) % env.n_actions)
        else:
            act = np.array([int(np.argmax(_phase_pressures(env, a))) for a in range(env.n_agents)])
        k += 1
        if speed_check and env.cfg.backend == "cityflow":
            env.sim.set_phases(act)
            for _ in range(env.cfg.decision_interval):
                env.sim.step_second()
                sp = env.sim.eng.get_vehicle_speed()
                halted_by_speed += sum(1 for v in sp.values() if v < 0.1)
                halted_by_lane += sum(env.sim._lane_wait.values())
            env.steps += 1
            if env.sim.t >= env.cfg.horizon:
                break
        else:
            _, _, _, trunc, _ = env.step(act)
            if trunc:
                break
    m = env.metrics()
    if speed_check and env.cfg.backend == "cityflow":
        m["halted_vehicle_seconds_by_speed"] = halted_by_speed
        m["halted_vehicle_seconds_by_lane_count"] = halted_by_lane
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/revision/validate_metrics.json"))
    ap.add_argument("--backends", default="queuesim,cityflow")
    ap.add_argument("--speed-check", action="store_true")
    a = ap.parse_args()
    rep = {"python": platform.python_version(), "platform": platform.platform(), "runs": [], "failures": []}
    n_sched = {}
    for backend in a.backends.split(","):
        for demand in ("real", "x1.3_jitter30"):
            base = default_env_config(ROOT, "jinan", "real", backend=backend, seed=11)
            if demand != "real":
                base = replace(base, demand_scale=1.3, departure_jitter=30)
            for pol in ("fixed", "maxpressure"):
                t0 = time.perf_counter()
                m = run(TrafficMAEnv(base), pol, a.speed_check)
                m = {k: v for k, v in m.items() if k != "time"}
                m.update(backend=backend, demand=demand, controller=pol, wall_s=round(time.perf_counter() - t0, 2))
                rep["runs"].append(m)
                print(json.dumps(m), flush=True)
                tag = f"{backend}/{demand}/{pol}"
                n_sched[(backend, demand)] = m["n_scheduled_total"]
                if not m["conservation_ok"]:
                    rep["failures"].append(f"{tag}: conservation")
                if m["n_generated"] != m["n_scheduled_total"]:
                    rep["failures"].append(f"{tag}: generated {m['n_generated']} != scheduled {m['n_scheduled_total']}")
                if backend == "cityflow":
                    if m.get("schedule_mismatch", 0):
                        rep["failures"].append(f"{tag}: {m['schedule_mismatch']} vehicles off schedule")
                    if not math.isclose(m["att_all"], m["avg_travel_time"], rel_tol=0, abs_tol=1e-6):
                        rep["failures"].append(f"{tag}: att_all {m['att_all']} != engine ATT {m['avg_travel_time']}")
                    if "halted_vehicle_seconds_by_speed" in m:
                        hs, hl = m["halted_vehicle_seconds_by_speed"], m["halted_vehicle_seconds_by_lane_count"]
                        m["halted_gap_rel"] = (hs - hl) / max(hs, 1)
                        if hl > hs or m["halted_gap_rel"] > 0.01:
                            rep["failures"].append(f"{tag}: lane waiting count {hl} vs halted by speed {hs}")
                else:
                    if not math.isclose(m["avg_wait_all"], m["avg_waiting_time"], rel_tol=0, abs_tol=1e-9):
                        rep["failures"].append(f"{tag}: harmonised wait != legacy wait")
    for demand in ("real", "x1.3_jitter30"):
        v = {b: n for (b, d), n in n_sched.items() if d == demand}
        if len(set(v.values())) > 1:
            rep["failures"].append(f"{demand}: scheduled vehicles differ across backends {v}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=2))
    print("FAILURES:" if rep["failures"] else "all checks passed", *rep["failures"], sep="\n  ")
    sys.exit(1 if rep["failures"] else 0)


if __name__ == "__main__":
    main()
