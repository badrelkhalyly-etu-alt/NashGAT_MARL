"""Communication interventions on frozen policies (campaign c10; evaluation only, no training).

    python scripts/revision/comm_eval.py --runs <run_dir> [<run_dir> ...] --out <json>
                                         [--fail 0,0.1,0.3,0.5,1.0] [--episodes 10] [--seed-base 70000]

Every run is loaded only if its DONE.json hashes match (verify_run). For each message-loss
probability p, each active message is dropped independently with probability p (p = 1: no
communication at all), and the policy is evaluated on the same seeds for every p (common
random numbers), so differences between p values are paired. Gates are left as learned.
Reported per run and p: the evaluate() metrics (travel time, waiting, queue, J_i, messages).

With --traffic-analysis (reviewer comment R2-26), each run is also rolled out (p = 0, the same
seeds) recording, per agent and decision: the gate (did the agent transmit), its local queue,
the number of messages it received, and whether it switched phase. Reported (descriptive,
exploratory): transmission rate by local-queue quintile, the point-biserial correlation
between transmitting and the local queue, and the phase-switch rate with versus without
received messages; and, for the stability of the learned communication structure across
training runs (R1-04), the activation rate of every directed edge of E_0 (share of decisions
in which a message was delivered on it) and every agent's transmission rate, which the
analysis compares between seeds. These are associations in the learned policy, not causal effects.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import atomic_json, load_run, verify_run  # noqa: E402

import numpy as np  # noqa: E402


def traffic_analysis(tr, seeds: list[int]) -> dict:
    """Gate / queue / received-message / phase-switch associations over the given seeds (p = 0)."""
    env = tr.env
    nm = env.n_movements
    ei = tr.edge_index_np
    G, Q, RCV, SW, M = [], [], [], [], []
    for s in seeds:
        tr.seed_episode(s)
        b = tr.rollout()
        q = b["obs"][:, :, :nm].sum(-1) * env.cfg.obs_scale  # local queue (vehicles) per agent
        rcv = np.stack([np.bincount(ei[1][m], minlength=tr.N) for m in b["mask"].astype(bool)])
        sw = np.vstack([np.zeros((1, tr.N)), (b["act"][1:] != b["act"][:-1]).astype(float)])
        G.append(b["gate"]), Q.append(q), RCV.append(rcv), SW.append(sw), M.append(b["mask"])
    edge_rate = np.concatenate(M).astype(float).mean(0)
    agent_rate = np.concatenate(G).astype(float).mean(0)
    G, Q, RCV, SW = (np.concatenate(x).ravel().astype(float) for x in (G, Q, RCV, SW))
    edges = np.quantile(Q, [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(Q, edges)
    out = {"n_agent_decisions": int(G.size), "transmit_rate": float(G.mean()),
           "queue_quintile_edges": edges.tolist(),
           "transmit_rate_by_queue_quintile": [float(G[bins == k].mean()) if (bins == k).any() else None
                                               for k in range(5)],
           "corr_transmit_vs_local_queue": float(np.corrcoef(G, Q)[0, 1]) if G.std() > 0 and Q.std() > 0 else None,
           "switch_rate_with_messages": float(SW[RCV > 0].mean()) if (RCV > 0).any() else None,
           "switch_rate_without_messages": float(SW[RCV == 0].mean()) if (RCV == 0).any() else None,
           "share_decisions_with_messages": float((RCV > 0).mean()),
           "edge_index": ei.tolist(), "edge_activation_rate": edge_rate.tolist(),
           "agent_transmission_rate": agent_rate.tolist()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fail", default="0,0.1,0.3,0.5,1.0")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed-base", type=int, default=70_000)
    ap.add_argument("--traffic-analysis", action="store_true", help="R2-26 associations (see the docstring)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    probs = [float(x) for x in a.fail.split(",")]
    seeds = [a.seed_base + e for e in range(a.episodes)]
    res = {"fail_probs": probs, "seeds": seeds, "runs": {}}
    for r in a.runs:
        done = verify_run(Path(r))
        tr, conf = load_run(Path(r))
        if not tr.uses_messages:
            res["runs"][r] = {"skipped": "policy does not use messages"}
            continue
        per = {}
        for p in probs:
            tr.graph.fail_prob = p
            per[str(p)] = tr.evaluate(seeds=seeds)
        res["runs"][r] = {"method": conf["algo"]["name"], "identity": done.get("identity"), "by_fail_prob": per}
        if a.traffic_analysis:
            tr.graph.fail_prob = 0.0
            res["runs"][r]["traffic_analysis"] = traffic_analysis(tr, seeds)
    atomic_json(res, Path(a.out))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
