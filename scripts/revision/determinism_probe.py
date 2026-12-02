"""Determinism probe of the CityFlow simulator alone (campaign c02_determinism).

    python scripts/revision/determinism_probe.py --out <dir>

Isolates the simulator from the learning code: a fixed, seeded open-loop sequence of phase
decisions (no network, no PyTorch) is replayed on full Jinan episodes, and a digest of the
complete lane state (vehicle and halting counts of every lane) is recorded after every
decision step. Conditions, for each CityFlow build:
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

    def episode(env, ballast=None):
        acts = np.random.default_rng(a.action_seed)  # same open-loop decisions in every episode
        bacts = np.random.default_rng(a.action_seed + 1)
        env.reset()
        if ballast is not None:
            ballast.reset()
        digests, done = [], False
        while not done:
            _, _, _, done, info = env.step(acts.integers(0, env.n_actions, env.n_agents))
            if ballast is not None:
                ballast.step(bacts.integers(0, ballast.n_actions, ballast.n_agents))
                if ballast.sim.t >= ballast.cfg.horizon:
                    ballast.reset()
            sim = env.sim
            state = (sorted(sim._lane_cnt.items()), sorted(sim._lane_wait.items()), sim.eng.get_vehicle_count())
            digests.append(hashlib.sha256(json.dumps(state).encode()).hexdigest()[:16])
        m = info["metrics"]
        return {"digests": digests, "avg_travel_time": m["avg_travel_time"], "throughput": m["throughput"]}

    env = make(a.env_seed)
    out = {"build": simulator_build(), "pid": os.getpid(), "runs": {}}
    out["runs"]["fresh_1"] = episode(env)
    out["runs"]["fresh_2"] = episode(env)  # env.reset() creates a new Engine
    out["runs"]["ballast"] = episode(env, ballast=make(a.env_seed + 7))
    Path(a.worker_out).write_text(json.dumps(out))


def build_stock(target: Path, log: Path) -> None:
    env = {**os.environ, "CITYFLOW_VARIANT": "stock", "CITYFLOW_TARGET": str(target), "PYTHON": sys.executable}
    with open(log, "w") as f:
        r = subprocess.run(["bash", str(ROOT / "scripts/install_cityflow.sh")], cwd=ROOT, env=env, stdout=f,
                           stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"stock CityFlow build failed (see {log})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--horizon", type=int, default=3600)
    ap.add_argument("--env-seed", type=int, default=0)
    ap.add_argument("--action-seed", type=int, default=12345)
    ap.add_argument("--worker-out", default="")
    a = ap.parse_args()
    if a.worker_out:
        return worker(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stock_dir = Path(tempfile.mkdtemp(prefix="cityflow_stock_"))  # private install, outside the results
    build_stock(stock_dir, out / "stock_build.log")
    builds = {"stock": str(stock_dir), "installed": ""}
    rep = {"horizon": a.horizon, "action_seed": a.action_seed, "processes": a.processes, "builds": {}}
    for name, path in builds.items():
        trajs, info = {}, None
        for p in range(a.processes):
            wo = out / f"worker_{name}_{p}.json"
            env = {**os.environ, "PYTHONHASHSEED": str(1000 + p), "OMP_NUM_THREADS": "1"}
            if path:
                env["PYTHONPATH"] = path + os.pathsep + env.get("PYTHONPATH", "")
            r = subprocess.run([sys.executable, __file__, "--out", str(out), "--worker-out", str(wo),
                                "--horizon", str(a.horizon), "--env-seed", str(a.env_seed),
                                "--action-seed", str(a.action_seed)], cwd=ROOT, env=env)
            if r.returncode:
                raise SystemExit(f"worker {name}/{p} failed")
            w = json.loads(wo.read_text())
            info = w["build"]
            for k, v in w["runs"].items():
                trajs[f"process{p}/{k}"] = v
            wo.unlink()
        ref_key = next(iter(trajs))
        ref = trajs[ref_key]["digests"]
        cmp = {}
        for k, v in trajs.items():
            first = next((t for t, (x, y) in enumerate(zip(ref, v["digests"])) if x != y), None)
            if first is None and len(ref) != len(v["digests"]):
                first = min(len(ref), len(v["digests"]))
            cmp[k] = {"identical_to_reference": first is None, "first_divergent_decision_step": first,
                      "avg_travel_time": v["avg_travel_time"], "throughput": v["throughput"]}
        rep["builds"][name] = {"build": info, "reference": ref_key, "n_decision_steps": len(ref),
                               "deterministic_in_all_conditions": all(c["identical_to_reference"]
                                                                      for c in cmp.values()),
                               "trajectories": cmp}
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
