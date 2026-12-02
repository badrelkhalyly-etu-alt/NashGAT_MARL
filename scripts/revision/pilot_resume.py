"""Pilot: interruption and resumption across PROCESSES, on the real simulator.

    python scripts/revision/pilot_resume.py --backend cityflow --out <dir>

1. Training: run A trains `--episodes` episodes in one process; run A2 repeats it in another
   process (run-to-run reproducibility, separates simulator nondeterminism from resume
   faults); run B is killed (status 75) after its checkpoint at `--stop-after` episodes and
   restarted by a second process. Histories and final actor/critic weights of A, A2 and B
   must be bit-identical; the first divergent episode and columns are reported otherwise.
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


def compare_histories(fa: Path, fb: Path, episodes: int) -> tuple[bool, dict | None]:
    """Bit-identity of two training histories (timing columns excluded); first divergence."""
    hA, hB = pd.read_csv(fa), pd.read_csv(fb)
    cols = [c for c in hA.columns if not c.endswith("_s")]
    if len(hA) != episodes or len(hB) != episodes:
        return False, {"episode": None, "reason": f"lengths {len(hA)}, {len(hB)}"}
    for e in range(episodes):
        diff = [c for c in cols if not (hA[c].iloc[e] == hB[c].iloc[e] or (pd.isna(hA[c].iloc[e]) and
                                                                           pd.isna(hB[c].iloc[e])))]
        if diff:
            return False, {"episode": e, "columns": diff}
    return True, None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="cityflow")
    ap.add_argument("--method", default="nashgat")
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--stop-after", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    for sub in ("uninterrupted", "repeat", "interrupted"):  # self-contained test: always start from scratch
        shutil.rmtree(out / sub, ignore_errors=True)
    rep = {"backend": a.backend, "method": a.method, "checks": {}, "failures": []}
    if a.backend == "cityflow":
        from nashgat.envs.cityflow_backend import simulator_build

        rep["simulator"] = simulator_build()
    rcA = train(out / "uninterrupted", a)
    rcA2 = train(out / "repeat", a)
    rcB1 = train(out / "interrupted", a, stop_after=a.stop_after)
    rcB2 = train(out / "interrupted", a)
    rep["return_codes"] = {"uninterrupted": rcA, "repeat": rcA2, "interrupted_first": rcB1,
                           "interrupted_resumed": rcB2}
    if rcA or rcA2 or rcB1 != 75 or rcB2:
        rep["failures"].append(f"unexpected return codes {rep['return_codes']} (expected 0, 0, 75, 0)")
    else:
        dA = out / "uninterrupted" / a.method / "seed0"
        dB = out / "interrupted" / a.method / "seed0"
        dA2 = out / "repeat" / a.method / "seed0"
        for key, d, what in (("repeat", dA2, "an independent repeat"), ("resume", dB, "resume")):
            same_hist, first = compare_histories(dA / "history.csv", d / "history.csv", a.episodes)
            mA, mB = torch.load(dA / "model.pt", weights_only=False), torch.load(d / "model.pt", weights_only=False)
            same_w = all(torch.equal(mA[n][k], mB[n][k]) for n in ("actor", "critic") for k in mA[n])
            name = "training_history_identical" if key == "resume" else "repeat_history_identical"
            rep["checks"][name] = bool(same_hist)
            rep["checks"][name.replace("history", "weights").replace("training_", "final_")] = bool(same_w)
            if first is not None:
                rep[f"first_divergence_{key}"] = first
            if not same_hist:
                rep["failures"].append(f"training history differs after {what}")
            if not same_w:
                rep["failures"].append(f"final weights differ after {what}")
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
