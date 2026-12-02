"""Network-wide approximate best response for a finished run (revision protocol).

    python scripts/revision/run_br.py <run_dir> --out <dir> [--agents all] [--episodes 20]
                                     [--eval-episodes 20] [--lr 5e-4]

Loads <run_dir>/config.json and model.pt, runs `network_best_response` (all agents by
default, paired evaluation under common random numbers, per-agent confidence intervals)
and writes <out>/nashconv.json, then <out>/DONE.json last. Progress is saved after every
agent in <out>/br_state.json: an interrupted call resumes at the next agent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, atomic_json, load_run  # noqa: E402

sys.path.insert(0, str(ROOT))
from nashgat.algos.best_response import network_best_response  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--agents", default="all")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--eval-seed-base", type=int, default=50_000)
    ap.add_argument("--lr", type=float, default=5e-4)
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE.json").exists():
        print("already complete:", out)
        return
    run = Path(a.run_dir)
    if not (run / "DONE.json").exists():
        sys.exit(f"{run} is not a completed run (no DONE.json)")
    tr, conf = load_run(run)
    agents = list(range(tr.N)) if a.agents == "all" else [int(x) for x in a.agents.split(",")]
    t0 = time.time()
    nc = network_best_response(tr, agents, episodes=a.episodes, eval_episodes=a.eval_episodes,
                               eval_seed_base=a.eval_seed_base, lr=a.lr, state_path=out / "br_state.json")
    nc.update(source_run=str(run), source_model_sha256=hashlib.sha256((run / "model.pt").read_bytes()).hexdigest(),
              backend=conf["env"]["backend"], method=conf["algo"]["name"], time_s_this_session=time.time() - t0)
    atomic_json(nc, out / "nashconv.json")
    atomic_json({"outputs": {f: hashlib.sha256((out / f).read_bytes()).hexdigest()
                             for f in ("nashconv.json", "br_state.json")},
                 "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, out / "DONE.json")
    print(json.dumps({"run": str(run), "sum_gain_raw": nc["sum_gain_raw"], "time_s": nc["time_s"]}))


if __name__ == "__main__":
    main()
