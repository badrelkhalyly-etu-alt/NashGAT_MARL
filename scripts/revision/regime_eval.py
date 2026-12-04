"""Campaign c12_operating_regimes: evaluation of FROZEN c04 policies under perturbations (EXPLORATORY).

    python scripts/revision/regime_eval.py model --run <c04 run dir> --experiment E1|E3|E4 --out <dir>
    python scripts/revision/regime_eval.py rules --experiment E1|E3|E4 --out <dir>

Nothing is trained. The design (conditions, common evaluation seeds, failure placements, demand
transformations, MaxPressure detector noise) is fixed in regimes_design.py and
revision/C12_PREREGISTRATION.md.

Provenance (cross-commit, evaluation only). The policies were produced at commit 128ae4c; this
script runs at a later commit, so the strict same-commit rule of common.verify_run is replaced,
for this exploratory campaign only, by the checks below, all against
revision/C12_SOURCE_MANIFEST.json (written from the imported, verified c04 results):
  * every tracked file of the `nashgat` package (algorithm, environment, simulator backend) has
    the SHA-256 it had at 128ae4c, and no file was added or removed;
  * the Jinan road network and flow file have the SHA-256 recorded at 128ae4c;
  * the installed CityFlow module is the validated deterministic-v1 build a48c3476...;
  * the run's DONE.json names commit 128ae4c and that build, and model.pt and config.json have the
    SHA-256 recorded both in DONE.json and in the manifest;
  * the frozen protocol (PROTOCOL_FROZEN.json) and the c12 pre-registration are unchanged.
Any failure stops the job before a policy is loaded.

Checkpointing. Each condition is written atomically to <out>/conditions/<name>.json as soon as its
10 episodes are done; a restarted job reuses a condition file only if it parses and records the
same condition, seeds, model and code commit, and recomputes it otherwise. <out>/results.json and
<out>/DONE.json (SHA-256 of every output) are written last.

Comparability with the rule-based controllers. Learned policies and rules are simulated by the same
environment class with the same configuration, on the same episode seeds; every episode records the
SHA-256 of the vehicle list it simulated, and the analysis requires these to be identical across
all controllers for each (condition, episode). Metrics come from the same sim.metrics() call.
Learned policies act stochastically (the protocol's nominal evaluation); rules are deterministic
given the demand (and, for MaxPressure in E1, the detector noise).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import regimes_design as D  # noqa: E402
from common import atomic_json  # noqa: E402
from manifest import git_commit  # noqa: E402

from nashgat.envs.roadnet import expand_departures  # noqa: E402
from nashgat.envs.traffic_env import EnvConfig, TrafficMAEnv, default_env_config  # noqa: E402

MANIFEST = ROOT / "revision/C12_SOURCE_MANIFEST.json"
PREREG = ROOT / "revision/C12_PREREGISTRATION.md"
GAMMA = 0.99


class ProvenanceError(RuntimeError):
    pass


# ------------------------------------------------------------------ provenance
def load_manifest(path: Path = MANIFEST) -> dict:
    return json.loads(Path(path).read_text())


def code_fingerprint(root: Path = ROOT) -> dict[str, str]:
    """SHA-256 (line endings normalised) of every .py file of the nashgat package."""
    pkg = Path(root) / "nashgat"
    return {p.relative_to(root).as_posix(): D.file_sha256(p, normalise_eol=True)
            for p in sorted(pkg.rglob("*.py")) if "__pycache__" not in p.parts}


def check_code(man: dict, root: Path = ROOT) -> None:
    have, want = code_fingerprint(root), man["code_sha256"]
    diff = sorted(set(have) ^ set(want)) + sorted(f for f in set(have) & set(want) if have[f] != want[f])
    if diff:
        raise ProvenanceError(f"nashgat package differs from commit {man['source_commit'][:10]}: {diff}")


def check_data(man: dict, root: Path = ROOT) -> None:
    cfg = default_env_config(root, "jinan", "real")
    for key, p in (("roadnet", cfg.roadnet), ("flow", cfg.flow)):
        if D.file_sha256(Path(p)) != man["data_sha256"][key]:
            raise ProvenanceError(f"{p} differs from the file used at commit {man['source_commit'][:10]}")


def check_simulator(man: dict) -> dict:
    from nashgat.envs.cityflow_backend import simulator_build

    sim = simulator_build()
    if sim != man["simulator"]:
        raise ProvenanceError(f"installed CityFlow build {sim} is not the build of the source runs {man['simulator']}")
    return sim


def check_frozen_documents(man: dict, root: Path = ROOT) -> None:
    frozen = json.loads((root / "revision/PROTOCOL_FROZEN.json").read_text())["protocol_sha256"]
    proto = D.file_sha256(root / "revision/EXPERIMENTAL_PROTOCOL.md", normalise_eol=True)
    if proto != frozen or frozen != man["protocol_sha256"]:
        raise ProvenanceError("the frozen experimental protocol changed")
    if D.file_sha256(root / "revision/C12_PREREGISTRATION.md", normalise_eol=True) != man["preregistration_sha256"]:
        raise ProvenanceError("revision/C12_PREREGISTRATION.md changed after it was pinned in the manifest")


def check_source_run(run: Path, man: dict) -> dict:
    """The run must be one of the manifest's c04 runs, complete and unmodified."""
    run = Path(run)
    key = f"{run.parent.name}/{run.name}"
    if key not in man["runs"]:
        raise ProvenanceError(f"{run} is not one of the c04 runs listed in the manifest")
    want = man["runs"][key]
    if not (run / "DONE.json").exists():
        raise ProvenanceError(f"{run}: no DONE.json")
    done = json.loads((run / "DONE.json").read_text())
    ident = done.get("identity") or {}
    if ident.get("commit") != man["source_commit"]:
        raise ProvenanceError(f"{run} was produced by commit {ident.get('commit')}, not {man['source_commit']}")
    if ident.get("simulator") != man["simulator"]:
        raise ProvenanceError(f"{run} was produced with CityFlow build {ident.get('simulator')}")
    for f in ("model.pt", "config.json"):
        h = D.file_sha256(run / f)
        if h != want[f] or h != done.get("outputs", {}).get(f):
            raise ProvenanceError(f"{run}/{f} does not have the SHA-256 recorded at {man['source_commit'][:10]}")
    return done


def check_environment(man: dict, root: Path = ROOT, simulator: bool = True) -> dict:
    check_frozen_documents(man, root)
    check_code(man, root)
    check_data(man, root)
    return check_simulator(man) if simulator else {}


# ------------------------------------------------------------------ environments
class RegimeEnv(TrafficMAEnv):
    """TrafficMAEnv (unchanged) whose vehicle list is recorded, with an optional heading-dependent
    demand scale (E4 directional). The package itself is not modified."""

    def __init__(self, cfg: EnvConfig, axis_scale: dict[str, float] | None = None):
        self.axis_scale = axis_scale
        self.departures_used = None
        super().__init__(cfg)
        if self.departures_used is None:  # untransformed demand: CityFlow reads the flow file itself
            self.departures_used = [d for d in expand_departures(self.raw_flows) if d[0] < self.cfg.horizon]

    def _departures(self):
        if self.axis_scale is None:
            deps = super()._departures()
        else:
            deps = expand_departures(self.raw_flows)
            deps = D.transform_departures_by_axis(deps, self.axis_scale, self.cfg.departure_jitter, self.rng,
                                                  self.cfg.horizon)
            deps = [d for d in deps if d[0] < self.cfg.horizon]
        self.departures_used = deps
        return deps

    def close(self) -> None:
        tmp = getattr(self.sim, "_tmp", None)
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def condition_env(base: EnvConfig, cond: dict, seed: int) -> RegimeEnv:
    """Environment of one condition and episode: the source configuration with the condition's
    overrides and env seed = episode seed (same demand realisation for every controller)."""
    return RegimeEnv(replace(base, **cond.get("env", {}), seed=int(seed)), cond.get("axis_scale"))


def rule_base_config(man: dict, root: Path = ROOT) -> EnvConfig:
    """Configuration of the rule-based runs: the c04 environment configuration (recorded in the
    manifest) on this machine's data paths."""
    cfg = default_env_config(root, "jinan", "real")
    rec = man["env_config"]
    return replace(cfg, **{f.name: rec[f.name] for f in fields(EnvConfig) if f.name in rec
                           and f.name not in ("roadnet", "flow", "seed")})


# ------------------------------------------------------------------ policies
def rebuild_trainer(run: Path, root: Path = ROOT):
    """common.load_run without its same-commit check (replaced by check_source_run)."""
    from nashgat.algos.mappo import AlgoConfig, MAPPOTrainer

    conf = json.loads((run / "config.json").read_text())
    algo = AlgoConfig(**{f.name: conf["algo"][f.name] for f in fields(AlgoConfig) if f.name in conf["algo"]})
    envc = EnvConfig(**{f.name: conf["env"][f.name] for f in fields(EnvConfig) if f.name in conf["env"]})
    for k in ("roadnet", "flow"):
        p = Path(getattr(envc, k))
        parts = p.as_posix().split("/data/raw/", 1)
        if not p.exists() and len(parts) == 2:
            envc = replace(envc, **{k: str(root / "data/raw" / parts[1])})
    seed = int(run.name[4:])
    tr = MAPPOTrainer(TrafficMAEnv(envc), algo, seed=seed)
    tr.load(run / "model.pt")
    return tr, conf


def episode_learned(tr, base: EnvConfig, cond: dict, seed: int) -> dict:
    env = condition_env(base, cond, seed)
    try:
        r = tr.evaluate(env=env, seeds=[seed])
        r["departures_sha256"] = D.departures_sha256(env.departures_used)
        r["n_vehicles_scheduled"] = len(env.departures_used)
    finally:
        env.close()
    return r


def episode_rule(base: EnvConfig, cond: dict, seed: int, policy: str) -> dict:
    """One episode of FixedTime (each phase 3 decisions = 30 s) or MaxPressure, as
    nashgat.rule_based.run_rule; in E1 MaxPressure reads queues and road counts with Gaussian
    detector noise of SD obs_noise_std x obs_scale vehicles (stream seeded by the episode seed)."""
    env = condition_env(base, cond, seed)
    try:
        env.rng.bit_generator.state = np.random.default_rng(int(seed) + 1).bit_generator.state
        noise_rng = np.random.default_rng([int(seed), 7])
        sd = float(env.cfg.obs_noise_std) * float(env.cfg.obs_scale)
        env.reset()
        k, rs = 0, []
        while True:
            if policy == "fixedtime":
                act = np.full(env.n_agents, (k // 3) % env.n_actions)
            elif policy == "maxpressure":
                act = np.array([int(np.argmax(D.phase_pressures(env.sim, a, env.n_actions, sd, noise_rng)))
                                for a in range(env.n_agents)])
            else:
                raise ValueError(policy)
            _, r, _, trunc, info = env.step(act)
            rs.append(r)
            k += 1
            if trunc:
                break
        R = np.array(rs)
        out = {kk: v for kk, v in info["metrics"].items() if kk != "time"}
        J = (GAMMA ** np.arange(len(R))[:, None] * R).sum(0)
        out.update(J_per_agent=J.tolist(), J_sum=float(J.sum()),
                   avg_queue_per_intersection=float(-R.mean() * env.cfg.reward_scale), n_episodes=1,
                   detector_noise_sd_vehicles=sd if policy == "maxpressure" else 0.0,
                   departures_sha256=D.departures_sha256(env.departures_used),
                   n_vehicles_scheduled=len(env.departures_used))
    finally:
        env.close()
    return out


# ------------------------------------------------------------------ resumable condition loop
def condition_identity(cond: dict, source: str, commit: str) -> dict:
    return {"condition_sha256": D.condition_sha256(cond), "eval_seeds": D.EVAL_SEEDS, "source": source,
            "commit": commit}


def load_condition(path: Path, ident: dict) -> dict | None:
    """A saved condition is reused only if it parses and has the same identity and all episodes."""
    try:
        rec = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    if rec.get("identity") != ident or len(rec.get("episodes", [])) != len(D.EVAL_SEEDS):
        return None
    return rec


def summary_att(eps: list[dict]) -> str:
    if "avg_travel_time" in eps[0]:
        return f"{np.mean([e['avg_travel_time'] for e in eps]):.1f} s"
    return ", ".join(f"{k} {np.mean([e[k]['avg_travel_time'] for e in eps]):.1f} s" for k in eps[0])


def check_env_config(cfg: EnvConfig, man: dict) -> None:
    """The evaluated configuration must be the c04 one (paths and seed aside)."""
    rec = man["env_config"]
    bad = [f.name for f in fields(EnvConfig) if f.name in rec and f.name not in ("roadnet", "flow", "seed")
           and getattr(cfg, f.name) != rec[f.name]]
    if bad:
        raise ProvenanceError(f"environment configuration differs from c04 in {bad}")


def run_conditions(out: Path, experiment: str, source: str, episode_fn, log=print) -> dict:
    """Evaluate every condition of the experiment (resuming at condition level); returns
    {condition name: record}. episode_fn(cond, seed) -> per-episode metrics."""
    out = Path(out)
    (out / "conditions").mkdir(parents=True, exist_ok=True)
    commit = git_commit()
    res = {}
    for cond in D.conditions(experiment):
        path = out / "conditions" / f"{cond['name']}.json"
        ident = condition_identity(cond, source, commit)
        rec = load_condition(path, ident)
        if rec is None:
            t0 = time.time()
            eps = [episode_fn(cond, s) for s in D.EVAL_SEEDS]
            rec = {"identity": ident, "condition": cond, "episodes": eps, "wall_s": time.time() - t0,
                   "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            atomic_json(rec, path)
            log(f"  {cond['name']}: ATT {summary_att(eps)} ({rec['wall_s']:.0f} s)")
        else:
            log(f"  {cond['name']}: reused")
        res[cond["name"]] = rec
    return res


def finish(out: Path, results: dict, identity: dict) -> None:
    out = Path(out)
    atomic_json({"label": "EXPLORATORY c12_operating_regimes (evaluation of frozen policies)",
                 "identity": identity, "conditions": results}, out / "results.json")
    files = ["results.json"] + [f"conditions/{n}.json" for n in results]
    atomic_json({"identity": identity, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "outputs": {f: D.file_sha256(out / f) for f in files}}, out / "DONE.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["model", "rules"])
    ap.add_argument("--experiment", required=True, choices=D.EXPERIMENTS)
    ap.add_argument("--run", help="c04 run directory (<method>/seed<s>) for kind=model")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch

    torch.set_num_threads(1)
    man = load_manifest()
    sim = check_environment(man)
    out = Path(a.out)
    base_ident = {"commit": git_commit(), "experiment": a.experiment, "source_commit": man["source_commit"],
                  "simulator": sim, "preregistration_sha256": man["preregistration_sha256"],
                  "manifest_sha256": D.file_sha256(MANIFEST, normalise_eol=True)}
    if a.kind == "model":
        if not a.run:
            ap.error("--run is required for kind=model")
        run = Path(a.run)
        check_source_run(run, man)
        tr, conf = rebuild_trainer(run)
        base = tr.env.cfg
        check_env_config(base, man)
        key = f"{run.parent.name}/{run.name}"
        ident = {**base_ident, "source_run": key, "model_sha256": man["runs"][key]["model.pt"],
                 "method": conf["algo"]["name"]}
        print(f"c12 {a.experiment} {key} (model {ident['model_sha256'][:12]})", flush=True)
        res = run_conditions(out, a.experiment, f"{key}:{ident['model_sha256']}",
                             lambda c, s: episode_learned(tr, base, c, s), log=lambda m: print(m, flush=True))
    else:
        base = rule_base_config(man)
        check_env_config(base, man)
        ident = {**base_ident, "controllers": D.RULES}
        print(f"c12 {a.experiment} rules", flush=True)
        res = run_conditions(out, a.experiment, "rules",
                             lambda c, s: {p: episode_rule(base, c, s, p) for p in D.RULES},
                             log=lambda m: print(m, flush=True))
    finish(out, res, ident)
    print("wrote", out / "DONE.json")


if __name__ == "__main__":
    main()
