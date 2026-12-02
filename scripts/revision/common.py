"""Small helpers shared by the revision scripts (loading a finished run, atomic writes)."""
from __future__ import annotations

import json
import os
from dataclasses import fields, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def atomic_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


def verify_run(run: Path) -> dict:
    """A frozen policy is only loaded from a COMPLETE run whose config and weights still have the
    SHA-256 recorded in its DONE.json; returns the DONE record (with the producing identity)."""
    import hashlib

    run = Path(run)
    if not (run / "DONE.json").exists():
        raise RuntimeError(f"{run}: not a completed run (no DONE.json); refusing to load its weights")
    done = json.loads((run / "DONE.json").read_text())
    for f in ("config.json", "model.pt"):
        h = done.get("outputs", {}).get(f)
        if h is None or hashlib.sha256((run / f).read_bytes()).hexdigest() != h:
            raise RuntimeError(f"{run}/{f}: missing from DONE.json or modified after completion")
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from manifest import git_commit

    made_by = (done.get("identity") or {}).get("commit")
    if made_by is not None and made_by != git_commit():
        raise RuntimeError(f"{run} was produced by commit {made_by}, the code here is {git_commit()}: "
                           "results of different commits are not combined")
    sim = (done.get("identity") or {}).get("simulator")
    if sim is not None:  # CityFlow-trained policy: evaluate it with the same simulator build only
        from nashgat.envs.cityflow_backend import simulator_build

        if simulator_build() != sim:
            raise RuntimeError(f"{run} was produced with CityFlow build {sim}, the installed build is "
                               f"{simulator_build()}: results of different simulator builds are not combined")
    return done


def load_run(run_dir: Path, backend: str | None = None):
    """Rebuild the trainer of a finished run_traffic.py run from config.json + model.pt.
    With `backend`, the same policy is placed in the other simulator (same roadnet, flows,
    horizon and decision interval): used for cross-simulator evaluation of frozen policies."""
    import sys

    sys.path.insert(0, str(ROOT))
    from nashgat.algos.mappo import AlgoConfig, MAPPOTrainer
    from nashgat.envs.traffic_env import EnvConfig, TrafficMAEnv

    run = Path(run_dir)
    verify_run(run)
    conf = json.loads((run / "config.json").read_text())
    algo = AlgoConfig(**{f.name: conf["algo"][f.name] for f in fields(AlgoConfig) if f.name in conf["algo"]})
    envc = EnvConfig(**{f.name: conf["env"][f.name] for f in fields(EnvConfig) if f.name in conf["env"]})
    # paths in config.json are those of the machine that trained the run: re-root them here
    for k in ("roadnet", "flow"):
        p = Path(getattr(envc, k))
        parts = p.as_posix().split("/data/raw/", 1)
        if not p.exists() and len(parts) == 2:
            envc = replace(envc, **{k: str(ROOT / "data/raw" / parts[1])})
    if backend:
        envc = replace(envc, backend=backend)
    seed = int(run.name[4:]) if run.name.startswith("seed") else int(conf["args"]["seed"])
    tr = MAPPOTrainer(TrafficMAEnv(envc), algo, seed=seed)
    tr.load(run / "model.pt")
    return tr, conf
