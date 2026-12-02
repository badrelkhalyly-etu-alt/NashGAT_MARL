"""Cost benchmark run BEFORE launching any campaign (COMPUTATIONAL_BUDGET.md).

For each method, a fresh trainer runs a few training episodes and one best-response
episode on the chosen backend. Reported per episode: wall time, rollout time,
simulator time (inside env.step), update time; inference cost (median wall time of one
joint actor forward pass for all agents, i.e. one control decision of the whole network,
over 200 repetitions on a real observation; reviewer comment R2-25); plus actor/critic
parameter counts, peak RSS and the hardware description. Results feed the budget; they are not
scientific results.

    python scripts/revision/benchmark.py --backend cityflow --episodes 3 --out results/revision/benchmark_cityflow.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nashgat.algos.best_response import approximate_best_response  # noqa: E402
from nashgat.algos.mappo import MAPPOTrainer, make_config  # noqa: E402
from nashgat.envs.traffic_env import TrafficMAEnv, default_env_config  # noqa: E402


def peak_rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        return float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="queuesim", choices=["queuesim", "cityflow"])
    ap.add_argument("--city", default="jinan")
    ap.add_argument("--methods", default="ippo,mappo,gnn_mappo,nash_mappo,nashgat")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--br-episodes", type=int, default=1)
    ap.add_argument("--no-br", action="store_true", help="training episodes only (parallel-scaling runs)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "results/revision/benchmark.json"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    rep = {"backend": a.backend, "city": a.city, "python": platform.python_version(), "torch": torch.__version__,
           "platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
           "torch_threads": a.threads, "cuda": torch.cuda.is_available(), "methods": {}}
    for m in a.methods.split(","):
        env = TrafficMAEnv(default_env_config(ROOT, a.city, "real", seed=0, backend=a.backend))
        tr = MAPPOTrainer(env, make_config(m, episodes=a.episodes), seed=0)
        tr.train(a.episodes)
        h = tr.history
        t0 = time.perf_counter()
        if not a.no_br:
            approximate_best_response(tr, agent=0, episodes=a.br_episodes, eval_episodes=1)
        br_wall = time.perf_counter() - t0 if not a.no_br else float("nan")
        row = {k: float(np.median([x[k] for x in h])) for k in ("wall_s", "rollout_s", "sim_s", "update_s")}
        obs, _ = env.reset()
        o = torch.as_tensor(obs).unsqueeze(0)
        E = tr.edge_index.shape[1]
        msk = torch.as_tensor(tr.graph.active_mask() if tr.uses_messages else np.zeros(E, bool)).unsqueeze(0)
        ea = torch.as_tensor(env.edge_features()).unsqueeze(0)
        times = []
        with torch.no_grad():
            for _ in range(200):
                t1 = time.perf_counter()
                tr._actor_forward(tr.actor, o, msk, ea)
                times.append(time.perf_counter() - t1)
        row["inference_ms_per_decision"] = float(np.median(times) * 1e3)
        row["inference_ms_per_agent_decision"] = row["inference_ms_per_decision"] / env.n_agents
        row.update(n_agents=env.n_agents, actor_params=sum(p.numel() for p in tr.actor.parameters()),
                   critic_params=sum(p.numel() for p in tr.critic.parameters()),
                   br_wall_s_for_1_train_plus_2_eval_episodes=br_wall, rss_mb=peak_rss_mb(),
                   est_hours_250_episodes=row["wall_s"] * 250 / 3600)
        rep["methods"][m] = row
        print(m, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
