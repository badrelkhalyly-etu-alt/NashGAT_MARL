"""Zero-shot transfer of frozen actors to another network (campaign c11; evaluation only).

    python scripts/revision/transfer_eval.py --runs <run_dir> [...] --city newyork --out <json>
                                             [--episodes 5] [--seed-base 80000] [--backend cityflow]

The actor (shared across intersections, local observations and messages) is copied into a
trainer built on the target network; the critic is not used for evaluation. Each run is
loaded only after its DONE.json hashes are verified. Same seeds for every run (paired).
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, atomic_json, load_run, verify_run  # noqa: E402

sys.path.insert(0, str(ROOT))
from nashgat.algos.mappo import MAPPOTrainer  # noqa: E402
from nashgat.envs.traffic_env import TrafficMAEnv, default_env_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--city", required=True, choices=["jinan", "hangzhou", "newyork"])
    ap.add_argument("--flow", default="real")
    ap.add_argument("--backend", default="cityflow", choices=["queuesim", "cityflow"])
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed-base", type=int, default=80_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    seeds = [a.seed_base + e for e in range(a.episodes)]
    res = {"city": a.city, "flow": a.flow, "backend": a.backend, "seeds": seeds, "runs": {}}
    for r in a.runs:
        done = verify_run(Path(r))
        src, conf = load_run(Path(r))
        env = TrafficMAEnv(default_env_config(ROOT, a.city, a.flow, horizon=src.env.cfg.horizon, backend=a.backend))
        tr = MAPPOTrainer(env, replace(src.cfg, critic="local"), seed=src.seed)
        tr.actor.load_state_dict(src.actor.state_dict())
        res["runs"][r] = {"method": conf["algo"]["name"], "identity": done.get("identity"),
                          "eval": tr.evaluate(seeds=seeds)}
    atomic_json(res, Path(a.out))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
