"""Determinism probe of the CityFlow simulator alone (campaign c02_determinism).

    python scripts/revision/determinism_probe.py --out <dir>

Isolates the simulator from the learning code: a fixed, seeded open-loop sequence of phase
decisions (no network, no PyTorch) is replayed on full Jinan episodes. Two digests are
recorded after every decision step:
  * "counts" (v4): vehicle and halting counts of every lane, and the vehicle count;
  * "vehicles" (v5, stronger): the ordered list of vehicle ids on every lane (the lane order
    is exactly what the tie-break decides), the exact speed and distance of every running
    vehicle, the set of vehicles including those waiting to be inserted, and the clock.
A divergence is therefore detected at the first decision step where any vehicle differs in
lane order, position or speed, usually earlier than in the counts.
Conditions, for each CityFlow build:
  * two worker PROCESSES (different heap layouts, different PYTHONHASHSEED);
  * in each process, two consecutive episodes on fresh Engine objects ("fresh"), and one
    episode while a second "ballast" Engine is stepped in between every decision with other
    actions, which interleaves heap allocations and changes the address order of vehicles.
Every trajectory is compared with the first one of the same build; the first divergent
decision step is reported. Builds: `stock` (unmodified pinned CityFlow, compiled here into
a private directory) and the installed build, which must be `deterministic-v1`
(scripts/patch_cityflow_determinism.py).

Expected if the diagnosis is right: stock trajectories may diverge between processes or
under the ballast condition; deterministic-v1 trajectories are identical in every
condition. The probe reports what it observes; it does not assume either outcome.

Impact on aggregate metrics (--impact-seeds, reported, never a pass/fail criterion): each
process also runs open-loop episodes for several further action seeds in both builds. For
each seed the report gives the stock-vs-stock difference between the two processes (the
stock build's own cross-process variability) and the patched-minus-stock difference of ATT
and throughput. The patch only fixes the order of vehicles that enter a lane in the same
second at exactly equal distance, which the stock build leaves to memory layout, so the
patched build is one admissible ordering of the stock dynamics; the comparison shows whether
its aggregate effect is within the stock build's own variability.

Limits (also written into the report):
  * a test, not a proof: two processes, one heap-perturbation condition, one demand, one
    environment seed, open-loop actions; other layouts or demands are not covered;
  * the digest covers the observable vehicle state, not CityFlow's internal random-number
    state or private buffers; a divergence that never reaches the vehicle state is not seen;
  * the closed-loop path (policy, learning, checkpoints) is tested by c02_pilot (repeat and
    resume runs), not here;
  * the lane-change sort that the patch also fixes is inactive (laneChange = false).
Writes <dir>/determinism_probe.json; exit status 1 if the installed build is not
deterministic in every condition (a stock divergence is a finding, not a failure).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def worker(a) -> None:
    sys.path.insert(0, str(ROOT))
    import numpy as np

    from nashgat.envs.cityflow_backend import simulator_build
    from nashgat.envs.traffic_env import TrafficMAEnv, default_env_config

    def make(seed):
        return TrafficMAEnv(default_env_config(ROOT, "jinan", "real", horizon=a.horizon, seed=seed, backend="cityflow"))

    def vehicle_state(eng):
        lanes = eng.get_lane_vehicles()
        return [sorted((k, list(v)) for k, v in lanes.items()), sorted(eng.get_vehicle_speed().items()),
                sorted(eng.get_vehicle_distance().items()), sorted(eng.get_vehicles(True)),
                eng.get_current_time()]

    def episode(env, ballast=None, action_seed=None):
        action_seed = a.action_seed if action_seed is None else action_seed
        acts = np.random.default_rng(action_seed)  # same open-loop decisions in every episode
        bacts = np.random.default_rng(action_seed + 1)
        env.reset()
        if ballast is not None:
            ballast.reset()
        digests, vdigests, done = [], [], False
        while not done:
            _, _, _, done, info = env.step(acts.integers(0, env.n_actions, env.n_agents))
            if ballast is not None:
                ballast.step(bacts.integers(0, ballast.n_actions, ballast.n_agents))
                if ballast.sim.t >= ballast.cfg.horizon:
                    ballast.reset()
            sim = env.sim
            state = (sorted(sim._lane_cnt.items()), sorted(sim._lane_wait.items()), sim.eng.get_vehicle_count())
            digests.append(hashlib.sha256(json.dumps(state).encode()).hexdigest()[:16])
            vdigests.append(hashlib.sha256(json.dumps(vehicle_state(sim.eng)).encode()).hexdigest()[:16])
        m = info["metrics"]
        return {"digests": digests, "vehicle_digests": vdigests, "avg_travel_time": m["avg_travel_time"],
                "throughput": m["throughput"]}

    env = make(a.env_seed)
    out = {"build": simulator_build(), "pid": os.getpid(), "runs": {}}
    out["runs"]["fresh_1"] = episode(env)
    out["runs"]["fresh_2"] = episode(env)  # env.reset() creates a new Engine
    out["runs"]["ballast"] = episode(env, ballast=make(a.env_seed + 7))
    out["impact"] = {}
    for s in [int(x) for x in a.impact_seeds.split(",") if x]:
        r = episode(env, action_seed=s)
        out["impact"][str(s)] = {"avg_travel_time": r["avg_travel_time"], "throughput": r["throughput"]}
    Path(a.worker_out).write_text(json.dumps(out))


LIMITS = ["test, not proof: 2 processes, 1 heap-perturbation condition, 1 demand (Jinan real), 1 environment seed, "
          "open-loop actions",
          "digest = observable vehicle state (lane order, speed, distance, waiting set, clock); internal RNG state "
          "and private buffers are not compared",
          "closed-loop determinism (policy, learning, checkpoint/resume) is tested by c02_pilot, not here",
          "the lane-change sort fixed by the patch is inactive (laneChange = false)",
          "aggregate impact: a few open-loop seeds; a descriptive comparison, not an equivalence test"]


def build_stock(target: Path, log: Path) -> None:
    """Compile the stock build; the complete compilation log is kept in <log> (CITYFLOW_BUILD_LOG)."""
    env = {**os.environ, "CITYFLOW_VARIANT": "stock", "CITYFLOW_TARGET": str(target), "PYTHON": sys.executable,
           "CITYFLOW_BUILD_LOG": str(log)}
    r = subprocess.run(["bash", str(ROOT / "scripts/install_cityflow.sh")], cwd=ROOT, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # everything is in the log
    if r.returncode:
        raise SystemExit(f"stock CityFlow build failed (see {log})")


def first_divergence(ref: list, other: list):
    first = next((t for t, (x, y) in enumerate(zip(ref, other)) if x != y), None)
    if first is None and len(ref) != len(other):
        first = min(len(ref), len(other))
    return first


def impact_summary(builds: dict) -> dict:
    """Patched-minus-stock and stock-vs-stock (two processes) differences per impact seed."""
    rows = []
    st, pa = builds.get("stock", {}).get("impact", {}), builds.get("installed", {}).get("impact", {})
    for s in sorted(set(st) & set(pa), key=int):
        row = {"action_seed": int(s)}
        for k in ("avg_travel_time", "throughput"):
            sv = [p[k] for p in st[s]]
            pv = [p[k] for p in pa[s]]
            row[f"{k}_stock"] = sv
            row[f"{k}_patched"] = pv
            row[f"{k}_stock_cross_process_absdiff"] = abs(sv[0] - sv[-1])
            row[f"{k}_patched_cross_process_absdiff"] = abs(pv[0] - pv[-1])
            row[f"{k}_patched_minus_stock"] = sum(pv) / len(pv) - sum(sv) / len(sv)
        rows.append(row)
    out = {"rows": rows}
    for k in ("avg_travel_time", "throughput"):
        if rows:
            out[f"{k}_max_abs_patched_minus_stock"] = max(abs(r[f"{k}_patched_minus_stock"]) for r in rows)
            out[f"{k}_max_stock_cross_process_absdiff"] = max(r[f"{k}_stock_cross_process_absdiff"] for r in rows)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--horizon", type=int, default=3600)
    ap.add_argument("--env-seed", type=int, default=0)
    ap.add_argument("--action-seed", type=int, default=12345)
    ap.add_argument("--worker-out", default="")
    ap.add_argument("--impact-seeds", default="101,102,103", help="action seeds of the aggregate-impact episodes")
    a = ap.parse_args()
    if a.worker_out:
        return worker(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stock_dir = Path(tempfile.mkdtemp(prefix="cityflow_stock_"))  # private install, outside the results
    build_stock(stock_dir, out / "stock_build.log")
    builds = {"stock": str(stock_dir), "installed": ""}
    rep = {"horizon": a.horizon, "action_seed": a.action_seed, "processes": a.processes, "limits": LIMITS,
           "builds": {}}
    impact = {}
    for name, path in builds.items():
        trajs, info = {}, None
        for p in range(a.processes):
            wo = out / f"worker_{name}_{p}.json"
            env = {**os.environ, "PYTHONHASHSEED": str(1000 + p), "OMP_NUM_THREADS": "1"}
            if path:
                env["PYTHONPATH"] = path + os.pathsep + env.get("PYTHONPATH", "")
            r = subprocess.run([sys.executable, __file__, "--out", str(out), "--worker-out", str(wo),
                                "--horizon", str(a.horizon), "--env-seed", str(a.env_seed),
                                "--action-seed", str(a.action_seed), "--impact-seeds", a.impact_seeds],
                               cwd=ROOT, env=env)
            if r.returncode:
                raise SystemExit(f"worker {name}/{p} failed")
            w = json.loads(wo.read_text())
            info = w["build"]
            for k, v in w["runs"].items():
                trajs[f"process{p}/{k}"] = v
            for s, v in w.get("impact", {}).items():
                impact.setdefault(name, {"impact": {}})["impact"].setdefault(s, []).append(v)
            wo.unlink()
        ref_key = next(iter(trajs))
        ref, vref = trajs[ref_key]["digests"], trajs[ref_key]["vehicle_digests"]
        cmp = {}
        for k, v in trajs.items():
            first = first_divergence(ref, v["digests"])
            vfirst = first_divergence(vref, v["vehicle_digests"])
            cmp[k] = {"identical_to_reference": first is None and vfirst is None,
                      "first_divergent_decision_step": first,
                      "first_divergent_decision_step_vehicle_state": vfirst,
                      "avg_travel_time": v["avg_travel_time"], "throughput": v["throughput"]}
        rep["builds"][name] = {"build": info, "reference": ref_key, "n_decision_steps": len(ref),
                               "deterministic_in_all_conditions": all(c["identical_to_reference"]
                                                                      for c in cmp.values()),
                               "trajectories": cmp}
    rep["aggregate_impact"] = impact_summary(impact)
    inst = rep["builds"]["installed"]
    rep["installed_variant"] = inst["build"]["cityflow_variant"]
    rep["failures"] = []
    if rep["installed_variant"] != "deterministic-v1":
        rep["failures"].append(f"installed CityFlow is {rep['installed_variant']}, not deterministic-v1")
    if not inst["deterministic_in_all_conditions"]:
        rep["failures"].append("installed CityFlow build is not deterministic across processes/heap layouts")
    (out / "determinism_probe.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "builds"} |
                     {b: rep["builds"][b]["deterministic_in_all_conditions"] for b in rep["builds"]}, indent=1))
    sys.exit(1 if rep["failures"] else 0)


if __name__ == "__main__":
    main()
