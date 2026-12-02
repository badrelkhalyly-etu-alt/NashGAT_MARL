"""Communication interventions on frozen policies (campaign c10; evaluation only, no training).

    python scripts/revision/comm_eval.py --runs <run_dir> [<run_dir> ...] --out <json>
                                         [--fail 0,0.1,0.3,0.5,1.0] [--episodes 10] [--seed-base 70000]

Every run is loaded only if its DONE.json hashes match (verify_run). For each message-loss
probability p, each active message is dropped independently with probability p (p = 1: no
communication at all), and the policy is evaluated on the same seeds for every p (common
random numbers), so differences between p values are paired. Gates are left as learned.
Reported per run and p: the evaluate() metrics (travel time, waiting, queue, J_i, messages).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import atomic_json, load_run, verify_run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fail", default="0,0.1,0.3,0.5,1.0")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed-base", type=int, default=70_000)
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
    atomic_json(res, Path(a.out))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
