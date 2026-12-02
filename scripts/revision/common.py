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


def load_run(run_dir: Path, backend: str | None = None):
    """Rebuild the trainer of a finished run_traffic.py run from config.json + model.pt.
    With `backend`, the same policy is placed in the other simulator (same roadnet, flows,
    horizon and decision interval): used for cross-simulator evaluation of frozen policies."""
    import sys

    sys.path.insert(0, str(ROOT))
    from nashgat.algos.mappo import AlgoConfig, MAPPOTrainer
    from nashgat.envs.traffic_env import EnvConfig, TrafficMAEnv

    run = Path(run_dir)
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
