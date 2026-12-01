"""Resumable, parallel campaign runner used by the Colab notebooks.

    python scripts/revision/run_campaign.py <campaign> --root <persistent_dir> [--workers N] [--dry-run]

A campaign is a named, versioned list of jobs (below). Each job is one call of a
repository script with explicit arguments; one process per job, one torch thread each.
Outputs go to <root>/<campaign>/; per-job logs to <root>/<campaign>/logs/.
A job whose completion marker exists is skipped, and run_traffic.py resumes an
interrupted training from its training_state.pt, so re-running the same cell after a
Colab disconnect continues where it stopped. A MANIFEST.json (SHA-256) is written at
the end of every invocation.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from manifest import write as write_manifest  # noqa: E402

MAIN5 = ["ippo", "mappo", "gnn_mappo", "nash_mappo", "nashgat"]


def _traffic(method, seed, out, backend, extra=()):
    label = method
    return {"name": f"{backend}_{label}_s{seed}",
            "cmd": [sys.executable, "scripts/run_traffic.py", "--method", method, "--seed", str(seed),
                    "--backend", backend, "--out", out, *extra],
            "done": Path(out) / label / f"seed{seed}" / "eval.json"}


# name -> (purpose, status). 'ready' campaigns can run; 'pending' ones are announced but their
# job lists are added only together with the frozen protocol (revision/EXPERIMENTAL_PROTOCOL.md).
CAMPAIGNS = {
    "c00_cityflow_smoke": ("Real 3600 s CityFlow episodes on Jinan (FixedTime, MaxPressure) next to QueueSim", "ready"),
    "c01_benchmark": ("Per-episode cost of the 5 main methods on QueueSim and CityFlow on this runtime", "ready"),
    "c01_reproduction_seed0": ("Retrain seed 0 of the 5 main methods with the submitted protocol (QueueSim) "
                               "and compare with the released evaluations (checkpoints were not released)", "ready"),
    "c03_simulator_validation": ("QueueSim vs CityFlow with identical demand and policies (harmonised metrics)", "pending"),
    "c04_cityflow_main": ("Main comparison in CityFlow: 9 methods x 10 seeds", "pending"),
    "c05_reward_mixing": ("Plain and gradient-matched reward-mixing baselines; credit assignment", "pending"),
    "c06_full_br": ("Best response for all 12 Jinan agents", "pending"),
    "c07_br_sensitivity": ("Best-response budget 20/50/100/200, two initialisations", "pending"),
    "c08_ablations": ("Ablations and sweeps with 10 seeds", "pending"),
    "c09_conflict": ("Strategic-conflict scenarios", "pending"),
    "c10_communication": ("Communication interventions and multi-seed analysis", "pending"),
    "c11_scalability": ("Hangzhou / New York, transfer, fine-tuning, timing", "pending"),
}


def campaign_jobs(name: str, root: Path) -> list[dict]:
    out = str(root / name)
    if CAMPAIGNS.get(name, ("", ""))[1] == "pending":
        raise KeyError(f"campaign {name} is announced but not yet released (its protocol is not frozen)")
    if name == "c00_cityflow_smoke":
        return [{"name": "cityflow_smoke", "cmd": [sys.executable, "scripts/revision/cityflow_smoke.py",
                                                   f"{out}/cityflow_smoke.json"],
                 "done": Path(out) / "cityflow_smoke.json"}]
    if name == "c01_benchmark":
        return [{"name": f"bench_{b}", "cmd": [sys.executable, "scripts/revision/benchmark.py", "--backend", b,
                                              "--episodes", "3", "--out", f"{out}/benchmark_{b}.json"],
                 "done": Path(out) / f"benchmark_{b}.json"} for b in ("queuesim", "cityflow")]
    if name == "c01_reproduction_seed0":
        # original protocol (QueueSim, 250 episodes, BR on agents 0,1,5) for seed 0 of the 5 main methods
        return [_traffic(m, 0, out, "queuesim") for m in MAIN5]
    raise KeyError(f"unknown campaign {name}; campaigns are added only together with a frozen protocol entry")


def run_job(job: dict, logdir: Path) -> tuple[str, int, float]:
    t0 = time.time()
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
    with open(logdir / f"{job['name']}.log", "a") as log:
        log.write(f"\n=== start {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} cmd: {' '.join(job['cmd'])}\n")
        log.flush()
        rc = subprocess.run(job["cmd"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        log.write(f"=== end rc={rc} wall_s={time.time() - t0:.1f}\n")
    return job["name"], rc, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("campaign", nargs="?")
    ap.add_argument("--root", help="persistent directory (Google Drive on Colab)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list", action="store_true", help="list the campaigns and, with --root, their progress")
    a = ap.parse_args()
    if a.list or not a.campaign:
        for n, (purpose, status) in CAMPAIGNS.items():
            prog = ""
            if a.root and status == "ready":
                jobs = campaign_jobs(n, Path(a.root))
                prog = f"{sum(j['done'].exists() for j in jobs)}/{len(jobs)} jobs done"
            print(f"{n:26s} {status:8s} {prog:16s} {purpose}")
        return
    if not a.root:
        ap.error("--root is required to run a campaign")
    root = Path(a.root)
    cdir = root / a.campaign
    logdir = cdir / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    jobs = campaign_jobs(a.campaign, root)
    todo = [j for j in jobs if not j["done"].exists()]
    print(f"campaign {a.campaign}: {len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run, "
          f"{a.workers} workers")
    if a.dry_run:
        for j in todo:
            print("  ", " ".join(j["cmd"]))
        return
    failed = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_job, j, logdir) for j in todo]
        for f in as_completed(futs):
            name, rc, wall = f.result()
            print(f"  {'OK  ' if rc == 0 else 'FAIL'} {name} ({wall / 60:.1f} min)", flush=True)
            if rc:
                failed.append(name)
    write_manifest(cdir, a.campaign)
    print(f"done; failed: {failed or 'none'}; manifest written")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
