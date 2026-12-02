"""Resumable, parallel campaign runner used by the Colab notebook (Part 10).

    python scripts/revision/run_campaign.py <campaign> --root <dir> [--workers N] [--dry-run]
    python scripts/revision/run_campaign.py --list [--root <dir>]

A campaign is a named list of jobs. Each job is one call of a repository script, one
process per job, one torch thread each; a job may depend on other jobs (`after`) and is
started only when they are complete. Outputs go to <root>/<campaign>/, per-job logs to
<root>/<campaign>/logs/.

Completion. A job is complete if and only if its marker <root>/<campaign>/markers/<job>.json
exists. The marker is written atomically by this runner after the job exited with status 0
AND its declared output exists; it records the SHA-256 of that output, the return code, the
wall time and the commit. A job killed at any point therefore never counts as complete, and
re-running the same command resumes it (run_traffic.py resumes training from
training_state.pt and skips finished stages). At the end of every invocation the runner
writes CAMPAIGN_STATUS.json (counts of complete / failed / blocked / pending jobs) and the
SHA-256 MANIFEST.json of the whole campaign directory.

Classes. 'light' campaigns (< ~1 h on 8 vCPUs) may run on ephemeral storage; 'long'
campaigns need persistent storage (Google Drive) or the explicit ZIP checkpoint-recovery
path of the notebook (export_results.py). 'gated' campaigns are confirmatory: they run only
from a commit that contains revision/PROTOCOL_FROZEN.json whose hash matches
revision/EXPERIMENTAL_PROTOCOL.md (the protocol is frozen before confirmatory runs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from manifest import git_commit  # noqa: E402
from manifest import write as write_manifest  # noqa: E402

PY = sys.executable
MAIN5 = ["ippo", "mappo", "gnn_mappo", "nash_mappo", "nashgat"]
# explicit reward-mixing controls (Reviewer 2): plain PPO on (1-a) team + a own reward, with
# a = lambda/(1+lambda) = 1/3 matched to lambda = 0.5 (Prop. 4), MLP and gated-GAT versions.
MIXING = ["mix_mappo", "mix_gat_mappo"]
SEEDS10 = list(range(10))

# name -> (class, status, purpose)
CAMPAIGNS = {
    "c00_cityflow_smoke": ("light", "ready", "Real 3600 s CityFlow episodes on Jinan (FixedTime, MaxPressure) next to QueueSim"),
    "c01_benchmark": ("light", "ready", "Per-episode cost of the 5 main methods on QueueSim and CityFlow on this runtime"),
    "c01_reproduction_seed0": ("light", "ready", "Retrain seed 0 of the 5 main methods with the submitted protocol (QueueSim) "
                                                 "and compare with the released evaluations"),
    "c02_scaling": ("light", "ready", "Throughput with 1, 2, 4, 8 concurrent CityFlow training processes"),
    "c02_pilot": ("light", "ready", "TECHNICAL VALIDATION: short CityFlow training, checkpoint/resume across processes, "
                                    "evaluation suite, 12-agent best response, artefacts, markers, export"),
    "c03_simulator_validation": ("light", "ready", "QueueSim vs CityFlow: harmonised-metric validation, rule-based "
                                                   "controllers on 6 demands, frozen policies on both simulators"),
    "c04_cityflow_main": ("long", "gated", "CONFIRMATORY main comparison in CityFlow: 5 original methods + 2 reward-"
                                           "mixing controls x 10 seeds, 250 episodes, 20 paired evaluation episodes"),
    "c05_reward_mixing": ("long", "pending", "Mixing coefficient sweep a in {0.1, 0.3, 0.5}; critic / credit study"),
    "c06_full_br": ("long", "gated", "CONFIRMATORY network-wide best response (12 agents) for the c04 models"),
    "c07_br_sensitivity": ("long", "pending", "Best-response budget 20/50/100/200, two initialisations"),
    "c08_ablations": ("long", "pending", "Ablations and sweeps with 10 seeds"),
    "c09_conflict": ("long", "pending", "Strategic-conflict scenarios"),
    "c10_communication": ("long", "pending", "Communication interventions and multi-seed analysis"),
    "c11_scalability": ("long", "pending", "Hangzhou / New York, transfer, fine-tuning, timing"),
}


def _traffic(method, seed, out, backend, extra=(), name=None, after=()):
    return {"name": name or f"{backend}_{method}_s{seed}",
            "cmd": [PY, "scripts/run_traffic.py", "--method", method, "--seed", str(seed), "--backend", backend,
                    "--out", out, *extra],
            "done": Path(out) / method / f"seed{seed}" / "DONE.json", "after": list(after)}


def protocol_frozen() -> tuple[bool, str]:
    f = ROOT / "revision/PROTOCOL_FROZEN.json"
    if not f.exists():
        return False, "revision/PROTOCOL_FROZEN.json not in this commit: the experimental protocol is not frozen yet"
    want = json.loads(f.read_text()).get("protocol_sha256")
    have = hashlib.sha256((ROOT / "revision/EXPERIMENTAL_PROTOCOL.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if want != have:
        return False, "EXPERIMENTAL_PROTOCOL.md changed after it was frozen"
    return True, "frozen"


def campaign_jobs(name: str, root: Path) -> list[dict]:
    out = str(root / name)
    o = Path(out)
    status = CAMPAIGNS.get(name, ("", "", ""))[1]
    if status == "pending":
        raise KeyError(f"campaign {name} is announced but not implemented yet (see revision/REVISION_PLAN.md)")
    if name == "c00_cityflow_smoke":
        return [{"name": "cityflow_smoke", "cmd": [PY, "scripts/revision/cityflow_smoke.py", f"{out}/cityflow_smoke.json"],
                 "done": o / "cityflow_smoke.json", "after": []}]
    if name == "c01_benchmark":
        return [{"name": f"bench_{b}", "cmd": [PY, "scripts/revision/benchmark.py", "--backend", b, "--episodes", "3",
                                              "--out", f"{out}/benchmark_{b}.json"],
                 "done": o / f"benchmark_{b}.json", "after": []} for b in ("queuesim", "cityflow")]
    if name == "c01_reproduction_seed0":
        # original protocol (QueueSim, 250 episodes, legacy evaluation, BR on agents 0,1,5)
        return [_traffic(m, 0, out, "queuesim") for m in MAIN5]
    if name == "c02_scaling":
        return [{"name": "scaling_cityflow_nashgat",
                 "cmd": [PY, "scripts/revision/scaling.py", "--workers", "1,2,4,8", "--method", "nashgat",
                         "--backend", "cityflow", "--episodes", "3", "--out", f"{out}/scaling.json"],
                 "done": o / "scaling.json", "after": [], "exclusive": True}]
    if name == "c02_pilot":
        pilot = ["--episodes", "6", "--checkpoint-every", "2", "--eval-protocol", "crn", "--eval-episodes", "2",
                 "--br-agents", "all", "--br-episodes", "1", "--br-eval-episodes", "2"]
        jobs = [_traffic(m, 0, f"{out}/runs", "cityflow", pilot, name=f"pilot_{m}") for m in ("nashgat", "ippo", "mix_mappo")]
        jobs.append({"name": "pilot_resume", "cmd": [PY, "scripts/revision/pilot_resume.py", "--backend", "cityflow",
                                                     "--out", f"{out}/resume"],
                     "done": o / "resume/resume_report.json", "after": []})
        jobs.append({"name": "pilot_check", "cmd": [PY, "scripts/revision/pilot_check.py", out],
                     "done": o / "pilot_report.json", "after": [j["name"] for j in jobs]})
        return jobs
    if name == "c03_simulator_validation":
        jobs = [{"name": "validate_metrics", "cmd": [PY, "scripts/revision/validate_metrics.py", "--speed-check",
                                                     "--out", f"{out}/validate_metrics.json"],
                 "done": o / "validate_metrics.json", "after": []},
                {"name": "rules", "cmd": [PY, "scripts/revision/sim_validation.py", "rules", "--out", f"{out}/rules.json"],
                 "done": o / "rules.json", "after": []}]
        # frozen policies: trained in QueueSim (original protocol budget), evaluated in both simulators.
        # The CityFlow-trained policies of c04 are cross-evaluated in c04 itself.
        train = ["--episodes", "250", "--eval-protocol", "crn", "--eval-episodes", "5", "--skip-robustness", "--skip-br"]
        cross = []
        for m in MAIN5:
            tj = [_traffic(m, s, f"{out}/qs_runs", "queuesim", train, name=f"qs_{m}_s{s}") for s in (0, 1, 2)]
            jobs += tj
            cross.append({"name": f"cross_{m}", "after": [j["name"] for j in tj],
                          "cmd": [PY, "scripts/revision/sim_validation.py", "cross", "--episodes", "10", "--out",
                                  f"{out}/cross_{m}.json", "--runs", *[str(j["done"].parent) for j in tj]],
                          "done": o / f"cross_{m}.json"})
        jobs += cross
        jobs.append({"name": "summary", "cmd": [PY, "scripts/revision/sim_validation.py", "summarise", out],
                     "done": o / "summary.json", "after": [j["name"] for j in jobs]})
        return jobs
    if name == "c04_cityflow_main":
        ok, why = protocol_frozen()
        if not ok:
            raise PermissionError(f"{name} is confirmatory and gated: {why}")
        main = ["--episodes", "250", "--eval-protocol", "crn", "--eval-episodes", "20", "--robust-eval-episodes", "10",
                "--skip-br"]
        jobs = [_traffic(m, s, f"{out}/runs", "cityflow", main, name=f"cf_{m}_s{s}") for m in MAIN5 + MIXING for s in SEEDS10]
        for m in MAIN5 + MIXING:  # CityFlow-trained policies evaluated in QueueSim too (ranking agreement)
            tj = [j for j in jobs if j["name"].startswith(f"cf_{m}_s")]
            jobs.append({"name": f"cross_{m}", "after": [j["name"] for j in tj],
                         "cmd": [PY, "scripts/revision/sim_validation.py", "cross", "--episodes", "10", "--out",
                                 f"{out}/cross_{m}.json", "--runs", *[str(j["done"].parent) for j in tj]],
                         "done": o / f"cross_{m}.json"})
        return jobs
    if name == "c06_full_br":
        ok, why = protocol_frozen()
        if not ok:
            raise PermissionError(f"{name} is confirmatory and gated: {why}")
        src = root / "c04_cityflow_main/runs"
        return [{"name": f"br_{m}_s{s}", "cmd": [PY, "scripts/revision/run_br.py", str(src / m / f"seed{s}"),
                                                "--out", f"{out}/{m}/seed{s}", "--agents", "all", "--episodes", "20",
                                                "--eval-episodes", "20"],
                 "done": o / m / f"seed{s}" / "DONE.json", "after": [], "requires": src / m / f"seed{s}" / "DONE.json"}
                for m in MAIN5 + MIXING for s in SEEDS10]
    raise KeyError(f"unknown campaign {name}")


def marker_path(cdir: Path, job: dict) -> Path:
    return cdir / "markers" / f"{job['name']}.json"


def is_complete(cdir: Path, job: dict) -> bool:
    return marker_path(cdir, job).exists() and Path(job["done"]).exists()


def run_job(job: dict, cdir: Path) -> tuple[str, int, float]:
    t0 = time.time()
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
    logdir = cdir / "logs"
    with open(logdir / f"{job['name']}.log", "a") as log:
        log.write(f"\n=== start {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} commit {git_commit()} "
                  f"cmd: {' '.join(job['cmd'])}\n")
        log.flush()
        rc = subprocess.run(job["cmd"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        log.write(f"=== end rc={rc} wall_s={time.time() - t0:.1f}\n")
    wall = time.time() - t0
    if rc == 0 and Path(job["done"]).exists():
        mk = marker_path(cdir, job)
        mk.parent.mkdir(parents=True, exist_ok=True)
        tmp = mk.with_name(mk.name + ".tmp")
        tmp.write_text(json.dumps({"job": job["name"], "rc": rc, "wall_s": wall, "commit": git_commit(),
                                   "output": str(Path(job["done"]).relative_to(cdir)),
                                   "output_sha256": hashlib.sha256(Path(job["done"]).read_bytes()).hexdigest(),
                                   "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1))
        os.replace(tmp, mk)
    elif rc == 0:
        rc = 2  # exited cleanly without its output: not complete
    return job["name"], rc, wall


def write_status(cdir: Path, name: str, jobs: list[dict], failed: set, blocked: set) -> dict:
    complete = [j["name"] for j in jobs if is_complete(cdir, j)]
    st = {"campaign": name, "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "commit": git_commit(),
          "counts": {"jobs": len(jobs), "complete": len(complete), "failed": len(failed), "blocked": len(blocked),
                     "pending": len(jobs) - len(complete) - len(failed) - len(blocked)},
          "complete": len(complete) == len(jobs), "failed": sorted(failed), "blocked": sorted(blocked)}
    tmp = cdir / "CAMPAIGN_STATUS.json.tmp"
    tmp.write_text(json.dumps(st, indent=1))
    os.replace(tmp, cdir / "CAMPAIGN_STATUS.json")
    return st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("campaign", nargs="?")
    ap.add_argument("--root", help="campaign root (Google Drive or local)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list", action="store_true", help="list the campaigns and, with --root, their progress")
    a = ap.parse_args()
    if a.list or not a.campaign:
        for n, (cls, status, purpose) in CAMPAIGNS.items():
            prog = ""
            if a.root and status != "pending":
                try:
                    jobs = campaign_jobs(n, Path(a.root))
                    prog = f"{sum(is_complete(Path(a.root) / n, j) for j in jobs)}/{len(jobs)} jobs"
                except PermissionError:
                    prog = "protocol not frozen"
            print(f"{n:26s} {cls:5s} {status:8s} {prog:20s} {purpose}")
        return
    if not a.root:
        ap.error("--root is required to run a campaign")
    root = Path(a.root)
    cdir = root / a.campaign
    try:
        jobs = campaign_jobs(a.campaign, root)
    except (KeyError, PermissionError) as e:
        print(f"campaign {a.campaign} not run: {e}")
        sys.exit(3)
    (cdir / "logs").mkdir(parents=True, exist_ok=True)
    byname = {j["name"]: j for j in jobs}
    todo = [j for j in jobs if not is_complete(cdir, j)]
    print(f"campaign {a.campaign}: {len(jobs)} jobs, {len(jobs) - len(todo)} already complete, {len(todo)} to run, "
          f"{a.workers} workers, commit {git_commit()[:10]}", flush=True)
    if a.dry_run:
        for j in todo:
            print(f"  [{','.join(j['after']) or '-'}] ", " ".join(j["cmd"]))
        return
    failed, blocked, running = set(), set(), {}
    with ThreadPoolExecutor(a.workers) as ex:
        while True:
            for j in todo:
                n = j["name"]
                if n in running or n in failed or n in blocked or is_complete(cdir, j):
                    continue
                if any(d in failed or d in blocked for d in j["after"]) or \
                        ("requires" in j and not Path(j["requires"]).exists()):
                    blocked.add(n)
                    continue
                if not all(is_complete(cdir, byname[d]) for d in j["after"]):
                    continue
                if j.get("exclusive") and running:
                    continue
                if any(byname[r].get("exclusive") for r in running) or len(running) >= a.workers:
                    break
                running[n] = ex.submit(run_job, j, cdir)
            if not running:
                break
            fin, _ = wait(list(running.values()), return_when=FIRST_COMPLETED)
            for n, f in list(running.items()):
                if f in fin:
                    name, rc, wall = f.result()
                    del running[n]
                    print(f"  {'OK  ' if rc == 0 else 'FAIL'} {name} ({wall / 60:.1f} min)", flush=True)
                    if rc:
                        failed.add(name)
    st = write_status(cdir, a.campaign, jobs, failed, blocked)
    write_manifest(cdir, a.campaign)
    print(f"done: {st['counts']}; failed: {sorted(failed) or 'none'}; blocked: {sorted(blocked) or 'none'}; "
          f"manifest written", flush=True)
    sys.exit(0 if st["complete"] else 1)


if __name__ == "__main__":
    main()
