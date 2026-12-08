"""Resumable, parallel campaign runner used by the Colab notebook (Part 10).

    python scripts/revision/run_campaign.py <campaign> --root <dir> [--workers N] [--dry-run]
    python scripts/revision/run_campaign.py --list [--root <dir>]

A campaign is a named list of jobs. Each job is one call of a repository script, one
process per job, one torch thread each; a job may depend on other jobs (`after`) and is
started only when they are complete. Outputs go to <root>/<campaign>/, per-job logs to
<root>/<campaign>/logs/.

Completion. A job is complete if and only if its marker <root>/<campaign>/markers/<job>.json
exists AND its output still has the SHA-256 recorded in the marker AND marker and output were
produced by the current commit with the current command (interpreter and root abstracted). A
marker that fails one of these checks stops the campaign before anything runs: nothing is
skipped on stale evidence and results of different commits or configurations are never mixed
(CAMPAIGN_IDENTITY.json binds a campaign directory to one commit). The marker is written atomically by this runner after the job exited with status 0
AND its declared output exists; it records the SHA-256 of that output, the return code, the
wall time and the commit. A job killed at any point therefore never counts as complete, and
re-running the same command resumes it (run_traffic.py resumes training from
training_state.pt and skips finished stages). At the end of every invocation the runner
writes CAMPAIGN_STATUS.json (counts of complete / failed / blocked / pending jobs) and the
SHA-256 MANIFEST.json of the whole campaign directory.

Classes. 'light' campaigns (< ~1 h on 8 vCPUs) may run on ephemeral storage; 'long'
campaigns need working persistent storage (Google Drive, checked by the notebook); the
ZIP export of the notebook (export_results.py) is an additional copy, not a substitute. 'gated' campaigns are confirmatory: they run only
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
C12_SOURCE_COMMIT = "128ae4c022a4c14313676ca47ef672388c274d5b"  # = regimes_design.SOURCE_COMMIT (tested)

# name -> (class, status, purpose)
CAMPAIGNS = {
    "c00_cityflow_smoke": ("light", "ready", "Real 3600 s CityFlow episodes on Jinan (FixedTime, MaxPressure) next to QueueSim"),
    "c01_benchmark": ("light", "ready", "Per-episode cost of the 5 main methods on QueueSim and CityFlow on this runtime"),
    "c01_reproduction_seed0": ("light", "ready", "Retrain seed 0 of the 5 main methods with the submitted protocol (QueueSim) "
                                                 "and compare with the released evaluations"),
    "c02_scaling": ("light", "ready", "Throughput with 1, 2, 4, 8 concurrent CityFlow training processes"),
    "c02_scaling_repeat": ("light", "ready", "Repeated scaling benchmark: 1/2/4/6/8 processes x 4 episodes x 3 repeats "
                                             "in random order; steady-state and end-to-end throughput"),
    "c02_determinism": ("light", "ready", "CityFlow determinism probe: stock vs deterministic-v1 build, open-loop "
                                          "episodes across processes and heap layouts (vehicle-level state); "
                                          "impact of the patch on aggregate metrics (c03 rule runs repeated)"),
    "c02_pilot": ("light", "ready", "TECHNICAL VALIDATION: short CityFlow training, checkpoint/resume across processes, "
                                    "evaluation suite, 12-agent best response, artefacts, markers, export"),
    "c03_simulator_validation": ("light", "ready", "QueueSim vs CityFlow: harmonised-metric validation, rule-based "
                                                   "controllers on 6 demands, frozen policies on both simulators"),
    "c03b_spillback": ("light", "ready", "Spill-back diagnostics: road- and lane-level blocking, blocked discharge, "
                                         "entry backlog decomposed (rule controllers, 6 demands, both simulators)"),
    "c04_cityflow_main": ("long", "gated", "CONFIRMATORY main comparison in CityFlow: 5 original methods + 2 reward-"
                                           "mixing controls x 10 seeds, 250 episodes, 20 paired evaluation episodes"),
    "c05_reward_mixing": ("long", "gated", "EXPLORATORY mechanism study: mixing coefficient a in {0.1, 0.5} "
                                           "(1/3 is in c04), IPPO with a centralised critic, training budget "
                                           "250 -> 1000 episodes continued from c04 checkpoints"),
    "c06_full_br": ("long", "gated", "CONFIRMATORY network-wide best response (12 agents) for the c04 models"),
    "c07_br_sensitivity": ("long", "gated", "Best-response budget 50/100 (2 initialisations), 200 (1) and 20 "
                                            "(second initialisation) for 3 methods x 3 c04 seeds, all 12 agents"),
    "c08_ablations": ("long", "gated", "5 NashGAT ablations x 10 seeds; lambda and mu sweeps x 5 seeds"),
    "c09_conflict": ("long", "gated", "EXPLORATORY demand-stress scenario (x1.5, +-30 s jitter): "
                                      "4 methods x 5 seeds + 12-agent best response"),
    "c10_communication": ("long", "gated", "Message-loss interventions on frozen c04 graph policies (10 seeds); "
                                           "NashGAT trained with 30% message loss x 5 seeds"),
    "c11_scalability": ("long", "gated", "Training and inference timing on Jinan/Hangzhou/New York; Hangzhou "
                                         "training 5 methods x 5 seeds; "
                                         "zero-shot transfer of c04 actors; New York fine-tuning (50 episodes)"),
    "c12_operating_regimes": ("long", "derived", "EXPLORATORY, evaluation only: frozen c04 policies of 5 methods "
                                                 "(10 seeds) and MaxPressure/FixedTime under observation noise (E1), "
                                                 "controller failures (E3), heavy and directional demand (E4); "
                                                 "pre-registered in revision/C12_PREREGISTRATION.md"),
}


def _traffic(method, seed, out, backend, extra=(), name=None, after=(), tag="", requires=None):
    label = method + (f"_{tag}" if tag else "")
    job = {"name": name or f"{backend}_{label}_s{seed}",
           "cmd": [PY, "scripts/run_traffic.py", "--method", method, "--seed", str(seed), "--backend", backend,
                   "--out", out, *(["--tag", tag] if tag else []), *extra],
           "done": Path(out) / label / f"seed{seed}" / "DONE.json", "after": list(after)}
    if requires is not None:
        job["requires"] = requires
    return job


# evaluation used by every CityFlow training campaign after c04 (same as c04 without robustness)
EVAL_SHORT = ["--eval-protocol", "crn", "--eval-episodes", "20", "--skip-robustness", "--skip-br"]
SEEDS5 = list(range(5))


# agents of the best-response budget study (c07). "all" (12 agents) costs ~222 CPU-h; "0,1,5,6" ~76 CPU-h.
# To be fixed in EXPERIMENTAL_PROTOCOL.md before the freeze (see COMPUTATIONAL_BUDGET.md section 3).
C07_AGENTS = "all"


def _br(run_dir: Path, out: str, budget: int, offset: int = 0, name: str = "", agents: str = "all") -> dict:
    return {"name": name, "cmd": [PY, "scripts/revision/run_br.py", str(run_dir), "--out", out, "--agents", agents,
                                  "--episodes", str(budget), "--eval-episodes", "20",
                                  "--dev-seed-offset", str(offset)],
            "done": Path(out) / "DONE.json", "after": [], "requires": run_dir / "DONE.json"}


def artifacts_ok(done: Path) -> tuple[bool, str]:
    """A job output counts only if it is intact. JSON outputs must parse completely (a truncated
    file from an interrupted write is refused). A DONE.json additionally lists artifacts with their
    SHA-256 ("outputs"): every one must exist and still have that hash."""
    done = Path(done)
    if not done.exists():
        return False, f"{done} missing"
    if done.suffix == ".json":
        try:
            rec = json.loads(done.read_text())
        except (ValueError, UnicodeDecodeError) as e:
            return False, f"{done} is not valid JSON ({e})"
        if done.name == "DONE.json":
            outs = rec.get("outputs") if isinstance(rec, dict) else None
            if not outs:
                return False, f"{done} lists no artifacts"
            for f, h in outs.items():
                p = done.parent / f
                if not p.exists():
                    return False, f"{p} listed in {done.name} is missing"
                if hashlib.sha256(p.read_bytes()).hexdigest() != h:
                    return False, f"{p} does not match the SHA-256 in {done.name}"
    return True, "ok"


def _requires(job: dict) -> list:
    """Files produced by an EARLIER campaign that a job needs (a path or a list of paths)."""
    r = job.get("requires", [])
    return list(r) if isinstance(r, (list, tuple)) else [r]


def protocol_frozen() -> tuple[bool, str]:
    f = ROOT / "revision/PROTOCOL_FROZEN.json"
    if not f.exists():
        return False, "revision/PROTOCOL_FROZEN.json not in this commit: the experimental protocol is not frozen yet"
    want = json.loads(f.read_text()).get("protocol_sha256")
    have = hashlib.sha256((ROOT / "revision/EXPERIMENTAL_PROTOCOL.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if want != have:
        return False, "EXPERIMENTAL_PROTOCOL.md changed after it was frozen"
    return True, "frozen"


def technical_validation(root: Path) -> tuple[bool, str]:
    """Long campaigns need, under the same results root (one root per commit) and from the current
    commit: a passed c02_pilot (incl. bit-identical repeat and resume) and a passed determinism probe."""
    for camp, job, out, test in (
            ("c02_pilot", "pilot_check", "pilot_report.json",
             lambda r: r.get("passed") is True and r.get("resume", {}).get("training_history_identical") is True
             and r.get("resume", {}).get("repeat_history_identical") is True),
            ("c02_determinism", "determinism_probe", "determinism_probe.json",
             lambda r: r.get("failures") == [] and r.get("installed_variant") == "deterministic-v1")):
        cdir = root / camp
        jobs = [j for j in campaign_jobs(camp, root) if j["name"] == job]
        if not jobs or not is_complete(cdir, jobs[0], root):
            return False, f"{camp}/{job} has not completed at this commit under {root}"
        if not test(json.loads((cdir / out).read_text())):
            return False, f"{camp}/{out} reports a failure"
    return True, "technical validation passed"


def gate(name: str, root: Path) -> None:
    ok, why = protocol_frozen()
    if not ok:
        raise PermissionError(f"{name} is gated until the protocol is frozen: {why}")
    ok, why = technical_validation(root)
    if not ok:
        raise PermissionError(f"{name} is gated until the technical validation has passed: {why}")


def derived_gate(name: str, root: Path) -> Path:
    """Gate of a 'derived' campaign (c12): evaluation only, of policies produced at the SOURCE commit and read
    from that commit's results directory next to this one. Requires the frozen protocol unchanged, the c12
    pre-registration pinned in its manifest, and the technical gate (c02_determinism, c02_pilot) passed at the
    source commit in the source directory. Code, data, simulator and model identity are checked again by every
    job (regime_eval.py) before a policy is loaded. Returns the source results directory."""
    import regimes_design as D

    ok, why = protocol_frozen()
    if not ok:
        raise PermissionError(f"{name}: {why}")
    man = json.loads((ROOT / "revision/C12_SOURCE_MANIFEST.json").read_text())
    if D.file_sha256(ROOT / "revision/C12_PREREGISTRATION.md", normalise_eol=True) != man["preregistration_sha256"]:
        raise PermissionError(f"{name}: revision/C12_PREREGISTRATION.md differs from the version pinned in its manifest")
    src = Path(root).parent / f"commit_{D.SOURCE_COMMIT[:12]}"
    for camp, job, out, test in (
            ("c02_pilot", "pilot_check", "pilot_report.json",
             lambda r: r.get("passed") is True and r.get("resume", {}).get("training_history_identical") is True
             and r.get("resume", {}).get("repeat_history_identical") is True),
            ("c02_determinism", "determinism_probe", "determinism_probe.json",
             lambda r: r.get("failures") == [] and r.get("installed_variant") == "deterministic-v1")):
        cdir = src / camp
        try:
            ident = json.loads((cdir / "CAMPAIGN_IDENTITY.json").read_text())
            mk = json.loads((cdir / "markers" / f"{job}.json").read_text())
            rep = json.loads((cdir / out).read_text())
        except (OSError, ValueError) as e:
            raise PermissionError(f"{name}: technical gate of the source commit not found under {src} ({e})")
        if ident.get("commit") != D.SOURCE_COMMIT or mk.get("commit") != D.SOURCE_COMMIT or                 mk.get("output_sha256") != hashlib.sha256((cdir / out).read_bytes()).hexdigest() or not test(rep):
            raise PermissionError(f"{name}: {camp}/{out} under {src} is not a passed gate of commit {D.SOURCE_COMMIT[:10]}")
    return src


def campaign_jobs(name: str, root: Path) -> list[dict]:
    out = str(root / name)
    o = Path(out)
    status = CAMPAIGNS.get(name, ("", "", ""))[1]
    if status == "pending":
        raise KeyError(f"campaign {name} is announced but not implemented yet (see revision/REVISION_PLAN.md)")
    if status == "gated":
        gate(name, root)
    if status == "derived":
        src_root = derived_gate(name, root)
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
    if name == "c02_scaling_repeat":
        return [{"name": "scaling_repeat", "cmd": [PY, "scripts/revision/scaling.py", "--workers", "1,2,4,6,8",
                                                   "--method", "nashgat", "--backend", "cityflow", "--episodes", "4",
                                                   "--repeats", "3", "--out", f"{out}/scaling_repeat.json"],
                 "done": o / "scaling_repeat.json", "after": [], "exclusive": True}]
    if name == "c02_determinism":
        stock_rules = ROOT / "results/revision/colab/c03_simulator_validation/rules.json"  # stock build, 8035f7e
        return [{"name": "determinism_probe", "cmd": [PY, "scripts/revision/determinism_probe.py", "--out", out],
                 "done": o / "determinism_probe.json", "after": [], "exclusive": True},
                {"name": "rules_patched", "cmd": [PY, "scripts/revision/sim_validation.py", "rules",
                                                  "--out", f"{out}/rules_patched.json"],
                 "done": o / "rules_patched.json", "after": []},
                {"name": "patch_impact", "cmd": [PY, "scripts/revision/patch_impact.py", "--stock", str(stock_rules),
                                                 "--patched", f"{out}/rules_patched.json",
                                                 "--probe", f"{out}/determinism_probe.json",
                                                 "--out", f"{out}/patch_impact.json"],
                 "done": o / "patch_impact.json", "after": ["rules_patched", "determinism_probe"]}]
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
    if name == "c03b_spillback":
        return [{"name": "spillback", "cmd": [PY, "scripts/revision/spillback_diagnostics.py",
                                              "--out", f"{out}/spillback.json"],
                 "done": o / "spillback.json", "after": []}]
    if name == "c04_cityflow_main":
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
        src = root / "c04_cityflow_main/runs"
        return [{"name": f"br_{m}_s{s}", "cmd": [PY, "scripts/revision/run_br.py", str(src / m / f"seed{s}"),
                                                "--out", f"{out}/{m}/seed{s}", "--agents", "all", "--episodes", "20",
                                                "--eval-episodes", "20"],
                 "done": o / m / f"seed{s}" / "DONE.json", "after": [], "requires": src / m / f"seed{s}" / "DONE.json"}
                for m in MAIN5 + MIXING for s in SEEDS10]
    c04 = root / "c04_cityflow_main/runs"
    if name == "c05_reward_mixing":
        jobs = []
        for m in MIXING:
            for a in ("0.1", "0.5"):
                jobs += [_traffic(m, s, f"{out}/runs", "cityflow", ["--episodes", "250", "--set", f"mix_alpha={a}",
                                                                   *EVAL_SHORT], tag=f"a{a}") for s in SEEDS5]
        jobs += [_traffic("ippo", s, f"{out}/runs", "cityflow", ["--episodes", "250", "--set", "critic=central",
                                                                *EVAL_SHORT], tag="central") for s in SEEDS5]
        for m in ("ippo", "mappo", "nashgat"):  # training budget: continue the c04 checkpoints (bit-exact)
            for s in SEEDS5:
                st = c04 / m / f"seed{s}" / "training_state.pt"
                jobs.append(_traffic(m, s, f"{out}/budget", "cityflow",
                                     ["--episodes", "1000", "--init-state", str(st), *EVAL_SHORT], tag="ep1000",
                                     requires=c04 / m / f"seed{s}" / "DONE.json"))
        return jobs
    if name == "c07_br_sensitivity":
        jobs = []
        for m in ("ippo", "mappo", "nashgat"):
            for s in (0, 1, 2):
                for b, off in ((20, 1), (50, 0), (50, 1), (100, 0), (100, 1), (200, 0)):  # protocol v1.0 §4
                    jobs.append(_br(c04 / m / f"seed{s}", f"{out}/{m}/seed{s}/b{b}_init{off}", b, off,
                                    name=f"br_{m}_s{s}_b{b}_i{off}", agents=C07_AGENTS))
        return jobs
    if name == "c08_ablations":
        abl = ["nashgat_no_gnn", "nashgat_no_attention", "nashgat_no_nash", "nashgat_no_comm_penalty",
               "nashgat_static_graph"]
        jobs = [_traffic(m, s, f"{out}/runs", "cityflow", ["--episodes", "250", *EVAL_SHORT]) for m in abl for s in SEEDS10]
        for key, vals in (("nash_lambda", ("0.25", "1.0")), ("comm_mu", ("0.01", "0.2"))):
            for v in vals:
                jobs += [_traffic("nashgat", s, f"{out}/runs", "cityflow", ["--episodes", "250", "--set", f"{key}={v}",
                                                                           *EVAL_SHORT], tag=f"{key}{v}")
                         for s in SEEDS5]
        return jobs
    if name == "c09_conflict":
        jobs = []
        for m in ("ippo", "mappo", "nashgat", "mix_mappo"):
            for s in SEEDS5:
                t = _traffic(m, s, f"{out}/runs", "cityflow", ["--episodes", "250", "--env-set", "demand_scale=1.5",
                                                              "departure_jitter=30", *EVAL_SHORT], tag="dx1.5")
                b = _br(t["done"].parent, f"{out}/br/{m}/seed{s}", 20, name=f"br_{m}_s{s}")
                b.pop("requires")
                b["after"] = [t["name"]]
                jobs += [t, b]
        return jobs
    if name == "c10_communication":
        jobs = []
        for m in ("gnn_mappo", "nashgat", "mix_gat_mappo"):
            runs = [c04 / m / f"seed{s}" for s in SEEDS10]
            jobs.append({"name": f"comm_{m}", "cmd": [PY, "scripts/revision/comm_eval.py", "--runs", *map(str, runs),
                                                     "--episodes", "10", "--traffic-analysis",
                                                     "--out", f"{out}/comm_{m}.json"],
                         "done": o / f"comm_{m}.json", "after": [], "requires": [r / "DONE.json" for r in runs]})
        jobs += [_traffic("nashgat", s, f"{out}/runs", "cityflow", ["--episodes", "250", "--set", "comm_fail_prob=0.3",
                                                                   *EVAL_SHORT], tag="fail0.3") for s in SEEDS5]
        return jobs
    if name == "c11_scalability":
        jobs = [{"name": f"bench_{c}", "cmd": [PY, "scripts/revision/benchmark.py", "--backend", "cityflow", "--city", c,
                                              "--episodes", "1", "--no-br", "--out", f"{out}/benchmark_{c}.json"],
                 "done": o / f"benchmark_{c}.json", "after": [], "exclusive": True}
                for c in ("jinan", "hangzhou", "newyork")]
        jobs += [_traffic(m, s, f"{out}/hangzhou", "cityflow", ["--city", "hangzhou", "--episodes", "250", *EVAL_SHORT],
                          name=f"hz_{m}_s{s}", after=["bench_hangzhou"]) for m in MAIN5 for s in SEEDS5]
        for m in ("ippo", "mappo", "nashgat"):
            runs = [c04 / m / f"seed{s}" for s in SEEDS10]
            for c in ("hangzhou", "newyork"):
                jobs.append({"name": f"transfer_{m}_{c}",
                             "cmd": [PY, "scripts/revision/transfer_eval.py", "--runs", *map(str, runs), "--city", c,
                                     "--episodes", "5", "--out", f"{out}/transfer_{m}_{c}.json"],
                             "done": o / f"transfer_{m}_{c}.json", "after": [f"bench_{c}"],
                             "requires": [r / "DONE.json" for r in runs]})
        for m in ("ippo", "nashgat"):
            for s in (0, 1, 2):
                jobs.append(_traffic(m, s, f"{out}/newyork", "cityflow",
                                     ["--city", "newyork", "--episodes", "50", "--init-actor",
                                      str(c04 / m / f"seed{s}" / "model.pt"), "--eval-protocol", "crn",
                                      "--eval-episodes", "5", "--skip-robustness", "--skip-br"],
                                     name=f"ny_ft_{m}_s{s}", tag="ft50", after=["bench_newyork"],
                                     requires=c04 / m / f"seed{s}" / "DONE.json"))
        return jobs
    if name == "c12_operating_regimes":
        import regimes_design as D

        src = src_root / D.SOURCE_CAMPAIGN / "runs"
        jobs = []
        for e in D.EXPERIMENTS:  # priority E1 > E3 > E4; rules first in each block (cheap)
            jobs.append({"name": f"reg_{e}_rules", "after": [], "done": o / "rules" / e / "DONE.json",
                         "cmd": [PY, "scripts/revision/regime_eval.py", "rules", "--experiment", e,
                                 "--out", f"{out}/rules/{e}"]})
            for m in D.METHODS:
                for s in D.SEEDS:
                    run = src / m / f"seed{s}"
                    jobs.append({"name": f"reg_{e}_{m}_s{s}", "after": [], "requires": run / "DONE.json",
                                 "done": o / m / f"seed{s}" / e / "DONE.json",
                                 "cmd": [PY, "scripts/revision/regime_eval.py", "model", "--run", str(run),
                                         "--experiment", e, "--out", f"{out}/{m}/seed{s}/{e}"]})
        return jobs
    raise KeyError(f"unknown campaign {name}")


def marker_path(cdir: Path, job: dict) -> Path:
    return cdir / "markers" / f"{job['name']}.json"


def cmd_sha256(job: dict, root: Path) -> str:
    """Hash of the job's command with the interpreter and the campaign root abstracted away, so a
    campaign restored under another root (Drive vs local) keeps its identity."""
    src = str(Path(root).parent / f"commit_{C12_SOURCE_COMMIT[:12]}")  # c12 reads the source commit's directory
    parts = [str(x).replace(str(root), "<ROOT>").replace(src, "<SOURCE>").replace("\\", "/") for x in job["cmd"][1:]]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def job_state(cdir: Path, job: dict, root: Path) -> str:
    """'complete' only if the marker exists AND the output still has the marker's hash AND both were
    produced by the current commit with the current command; 'inconsistent' if a marker exists
    but one of these checks fails; 'todo' otherwise."""
    mk = marker_path(cdir, job)
    if not mk.exists():
        return "todo"
    m = json.loads(mk.read_text())
    out = Path(job["done"])
    ok = (out.exists() and hashlib.sha256(out.read_bytes()).hexdigest() == m.get("output_sha256")
          and m.get("commit") == git_commit() and m.get("cmd_sha256") == cmd_sha256(job, root)
          and artifacts_ok(out)[0])  # every artifact listed by a DONE.json, not only DONE.json itself
    return "complete" if ok else "inconsistent"


def is_complete(cdir: Path, job: dict, root: Path | None = None) -> bool:
    return job_state(cdir, job, root if root is not None else cdir.parent) == "complete"


def check_campaign_identity(cdir: Path, name: str) -> None:
    """A campaign directory belongs to one commit: refuse to add results from another commit."""
    p = cdir / "CAMPAIGN_IDENTITY.json"
    cur = {"campaign": name, "commit": git_commit()}
    if p.exists():
        prev = json.loads(p.read_text())
        if prev != cur:
            raise PermissionError(f"{cdir} was started at commit {prev.get('commit')}, the current code is "
                                  f"{cur['commit']}: use a new campaign root (or REPO_COMMIT={prev.get('commit')}) "
                                  "so that results of different commits are never mixed")
    else:
        cdir.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(cur, indent=1))
        os.replace(tmp, p)


def run_job(job: dict, cdir: Path, root: Path) -> tuple[str, int, float]:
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
    if rc == 0 and Path(job["done"]).exists() and not artifacts_ok(Path(job["done"]))[0]:
        rc = 2  # exited cleanly but its output is incomplete or corrupted: never marked complete
        with open(logdir / f"{job['name']}.log", "a") as log:
            log.write(f"=== output refused: {artifacts_ok(Path(job['done']))[1]}\n")
    if rc == 0 and Path(job["done"]).exists():
        mk = marker_path(cdir, job)
        mk.parent.mkdir(parents=True, exist_ok=True)
        tmp = mk.with_name(mk.name + ".tmp")
        tmp.write_text(json.dumps({"job": job["name"], "rc": rc, "wall_s": wall, "commit": git_commit(),
                                   "cmd_sha256": cmd_sha256(job, root),
                                   "output": str(Path(job["done"]).relative_to(cdir)),
                                   "output_sha256": hashlib.sha256(Path(job["done"]).read_bytes()).hexdigest(),
                                   "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1))
        os.replace(tmp, mk)
    elif rc == 0:
        rc = 2  # exited cleanly without its output: not complete
    return job["name"], rc, wall


def write_status(cdir: Path, name: str, jobs: list[dict], failed: set, blocked: set, root: Path) -> dict:
    complete = [j["name"] for j in jobs if is_complete(cdir, j, root)]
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
                    prog = f"{sum(is_complete(Path(a.root) / n, j, Path(a.root)) for j in jobs)}/{len(jobs)} jobs"
                except PermissionError:
                    prog = "gate not passed"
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
    try:
        check_campaign_identity(cdir, a.campaign)
    except PermissionError as e:
        print(f"campaign {a.campaign} not run: {e}")
        sys.exit(3)
    (cdir / "logs").mkdir(parents=True, exist_ok=True)
    byname = {j["name"]: j for j in jobs}
    bad = [j["name"] for j in jobs if job_state(cdir, j, root) == "inconsistent"]
    if bad:
        print(f"campaign {a.campaign} not run: completion markers that do not match their output, the current "
              f"commit or the current command: {bad[:10]}. Inspect them; delete a marker (and its outputs) to redo "
              "that job. Nothing was skipped or mixed.")
        sys.exit(3)
    todo = [j for j in jobs if not is_complete(cdir, j, root)]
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
                if n in running or n in failed or n in blocked or is_complete(cdir, j, root):
                    continue
                if any(d in failed or d in blocked for d in j["after"]) or \
                        not all(artifacts_ok(Path(r))[0] for r in _requires(j)):
                    blocked.add(n)
                    continue
                if not all(is_complete(cdir, byname[d], root) for d in j["after"]):
                    continue
                if j.get("exclusive") and running:
                    continue
                if any(byname[r].get("exclusive") for r in running) or len(running) >= a.workers:
                    break
                running[n] = ex.submit(run_job, j, cdir, root)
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
    st = write_status(cdir, a.campaign, jobs, failed, blocked, root)
    write_manifest(cdir, a.campaign)
    print(f"done: {st['counts']}; failed: {sorted(failed) or 'none'}; blocked: {sorted(blocked) or 'none'}; "
          f"manifest written", flush=True)
    sys.exit(0 if st["complete"] else 1)


if __name__ == "__main__":
    main()
