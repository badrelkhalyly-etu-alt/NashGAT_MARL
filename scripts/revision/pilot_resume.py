"""Pilot: interruption and resumption across PROCESSES, on the real simulator.

    python scripts/revision/pilot_resume.py --backend cityflow --out <dir>

1. Training: run A trains `--episodes` episodes in one process; run B is killed (status 75)
   after its checkpoint at `--stop-after` episodes and restarted by a second process. The
   two training histories and final actor/critic weights must be identical.
2. Best response: the network best response for two agents is computed once; then the
   result of the second agent is erased from the saved state (as if the process had been
   killed after the first agent) and the computation is resumed. The resumed result must be
   identical to the uninterrupted one.
Writes <out>/resume_report.json; exits with status 1 if a check fails. Technical
validation only: the numbers are not scientific results.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, atomic_json, load_run  # noqa: E402

sys.path.insert(0, str(ROOT))
from nashgat.algos.best_response import network_best_response  # noqa: E402


def train(out: Path, a, stop_after: int = 0) -> int:
    cmd = [sys.executable, "scripts/run_traffic.py", "--method", a.method, "--seed", "0", "--backend", a.backend,
           "--episodes", str(a.episodes), "--checkpoint-every", "1", "--skip-eval", "--out", str(out)]
    if stop_after:
        cmd += ["--stop-after", str(stop_after)]
    return subprocess.run(cmd, cwd=ROOT).returncode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="cityflow")
    ap.add_argument("--method", default="nashgat")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--stop-after", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    for sub in ("uninterrupted", "interrupted"):  # self-contained test: always start from scratch
        shutil.rmtree(out / sub, ignore_errors=True)
    rep = {"backend": a.backend, "method": a.method, "checks": {}, "failures": []}
    rcA = train(out / "uninterrupted", a)
    rcB1 = train(out / "interrupted", a, stop_after=a.stop_after)
    rcB2 = train(out / "interrupted", a)
    rep["return_codes"] = {"uninterrupted": rcA, "interrupted_first": rcB1, "interrupted_resumed": rcB2}
    if rcA or rcB1 != 75 or rcB2:
        rep["failures"].append(f"unexpected return codes {rep['return_codes']} (expected 0, 75, 0)")
    else:
        dA = out / "uninterrupted" / a.method / "seed0"
        dB = out / "interrupted" / a.method / "seed0"
        hA, hB = pd.read_csv(dA / "history.csv"), pd.read_csv(dB / "history.csv")
        timing = {"wall_s", "rollout_s", "sim_s", "update_s"}
        cols = [c for c in hA.columns if c not in timing]
        same_hist = len(hA) == len(hB) == a.episodes and hA[cols].equals(hB[cols])
        mA, mB = torch.load(dA / "model.pt", weights_only=False), torch.load(dB / "model.pt", weights_only=False)
        same_w = all(torch.equal(mA[n][k], mB[n][k]) for n in ("actor", "critic") for k in mA[n])
        rep["checks"]["training_history_identical"] = bool(same_hist)
        rep["checks"]["final_weights_identical"] = bool(same_w)
        if not same_hist:
            rep["failures"].append("training history differs after resume")
        if not same_w:
            rep["failures"].append("final weights differ after resume")
        # best-response resumption (2 agents, short budget)
        tr, _ = load_run(dA)
        kw = dict(episodes=1, eval_episodes=2)
        full = network_best_response(tr, [0, 5], state_path=out / "br_full.json", **kw)
        st = json.loads((out / "br_full.json").read_text())
        del st["agents_done"]["5"]
        (out / "br_cut.json").write_text(json.dumps(st))
        tr2, _ = load_run(dA)  # fresh process state is emulated by a fresh trainer
        resumed = network_best_response(tr2, [0, 5], state_path=out / "br_cut.json", **kw)
        g_full = [r["gain"] for r in full["per_agent"]]
        g_res = [r["gain"] for r in resumed["per_agent"]]
        rep["checks"]["br_resume_identical"] = g_full == g_res
        rep["br_gains"] = {"uninterrupted": g_full, "resumed": g_res}
        if g_full != g_res:
            rep["failures"].append(f"best response differs after resume: {g_full} vs {g_res}")
    atomic_json(rep, out / "resume_report.json")
    print(json.dumps(rep, indent=1))
    sys.exit(1 if rep["failures"] else 0)


if __name__ == "__main__":
    main()
