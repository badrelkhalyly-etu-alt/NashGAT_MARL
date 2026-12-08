"""Pre-specified design of campaign c12_operating_regimes (EXPLORATORY, evaluation only).

Everything that defines the experiment and its analysis is fixed here, before any run, and is
imported by the evaluation script (regime_eval.py), the campaign runner, the analysis
(analyse_c12.py) and the tests. revision/C12_PREREGISTRATION.md describes the same design in
words; its SHA-256 is pinned in revision/C12_SOURCE_MANIFEST.json and checked before the
campaign runs and before the analysis reads any result.

No model is trained. The 50 frozen c04 policies (5 methods x 10 seeds, commit 128ae4c) and two
rule-based references are evaluated under perturbations of the observation (E1), of the
controllers (E3) and of the demand (E4). E2 (message loss) is campaign c10; E5 is deferred.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SOURCE_COMMIT = "128ae4c022a4c14313676ca47ef672388c274d5b"
SOURCE_CAMPAIGN = "c04_cityflow_main"
CAMPAIGN = "c12_operating_regimes"

# reduced variant (authorised 2026-12-04): GNN-MAPPO and Nash-MAPPO are not evaluated
METHODS = ["nashgat", "ippo", "mappo", "mix_mappo", "mix_gat_mappo"]
COMPARATORS = ["ippo", "mappo", "mix_mappo", "mix_gat_mappo", "maxpressure", "fixedtime"]
TEAM_REWARD_CONTROL = "mappo"  # attribution rule: see crossover() in analyse_c12.py
RULES = ["maxpressure", "fixedtime"]
SEEDS = list(range(10))

# common evaluation seeds: episode e of EVERY condition, model and rule uses seed 90000 + e
# (action sampling, observation noise and, for transformed demand, the demand realisation)
EVAL_SEEDS = [90_000 + e for e in range(10)]

NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.5]  # SD on normalised observations; x obs_scale (20) = vehicles

# failed intersections (fixed-time 30 s fallback). Drawn ONCE with numpy default_rng(0), 3 distinct
# placements per k (see failure_placements()), plus the interior pair of c04.
FAILURES = {1: [[10], [7], [6]],
            2: [[4, 7]],
            3: [[0, 2, 3], [1, 7, 8], [6, 8, 10]],
            6: [[0, 2, 3, 7, 8, 10], [0, 1, 5, 6, 9, 11], [0, 1, 2, 8, 10, 11]]}

DEMAND_JITTER = 30  # +- s, as the c04 x1.3 condition
DEMAND_UNIFORM = [1.15, 1.3, 1.5]
# directional imbalance: x1.5 on routes whose entry road runs along one axis, x1.0 on the others.
# Jinan road ids are road_<x>_<y>_<d> with d = 0 east, 1 north, 2 west, 3 south (heading of the road).
DEMAND_AXIS = {"WE": (0, 2), "NS": (1, 3)}
DEMAND_AXIS_FACTOR = 1.5

PRACTICAL_THRESHOLD_S = 5.0  # an advantage counts as practical only if the mean ATT difference is <= -5 s
ALPHA = 0.05
BOOTSTRAP = {"resamples": 2000, "seed": 0}


def failure_placements(seed: int = 0, n_agents: int = 12) -> dict[int, list[list[int]]]:
    """How FAILURES was drawn (k = 1, 3, 6; the c04 pair {4, 7} is added by hand)."""
    rng = np.random.default_rng(seed)
    out = {}
    for k in (1, 3, 6):
        s: list[list[int]] = []
        while len(s) < 3:
            c = sorted(int(x) for x in rng.choice(n_agents, k, replace=False))
            if c not in s:
                s.append(c)
        out[k] = s
    return out


def conditions(experiment: str) -> list[dict]:
    """The conditions of one experiment, in run order. Each has a unique name, the EnvConfig
    overrides it applies, the axis scaling (E4 directional) and its factor level."""
    if experiment == "E1":
        return [{"name": f"noise_{s:g}", "experiment": "E1", "factor": "obs_noise_std", "level": s,
                 "env": {"obs_noise_std": s}} for s in NOISE_LEVELS]
    if experiment == "E3":
        out = []
        for k, places in FAILURES.items():
            for p in places:
                out.append({"name": "fail_" + "-".join(map(str, p)), "experiment": "E3", "factor": "n_failed",
                            "level": k, "env": {"failed_agents": list(p)}})
        return out
    if experiment == "E4":
        out = [{"name": f"demand_x{f:g}", "experiment": "E4", "factor": "demand_scale", "level": f,
                "env": {"demand_scale": f, "departure_jitter": DEMAND_JITTER}} for f in DEMAND_UNIFORM]
        out += [{"name": f"demand_{ax}_x{DEMAND_AXIS_FACTOR:g}", "experiment": "E4", "factor": "demand_axis",
                 "level": ax, "env": {"departure_jitter": DEMAND_JITTER},
                 "axis_scale": {str(d): DEMAND_AXIS_FACTOR for d in dirs}} for ax, dirs in DEMAND_AXIS.items()]
        return out
    raise KeyError(experiment)


EXPERIMENTS = ["E1", "E3", "E4"]
REFERENCE = "noise_0"  # nominal re-evaluation on the common seeds: reference of every degradation


def all_conditions() -> list[dict]:
    return [c for e in EXPERIMENTS for c in conditions(e)]


def condition_sha256(cond: dict) -> str:
    return hashlib.sha256(json.dumps({**cond, "eval_seeds": EVAL_SEEDS}, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------ demand transformation (E4)
def road_heading(road: str) -> int:
    return int(road.rsplit("_", 1)[1])


def transform_departures_by_axis(deps: list[tuple[int, list[str]]], axis_scale: dict[str, float], jitter: int,
                                 rng: np.random.Generator, horizon: int) -> list[tuple[int, list[str]]]:
    """Same rule as nashgat.envs.traffic_env.transform_departures, with a scale that depends on the
    heading of the route's entry road (missing headings: scale 1). With a constant scale for every
    heading it draws exactly the same vehicles as transform_departures (tested)."""
    out = []
    for t, rt in deps:
        scale = float(axis_scale.get(str(road_heading(rt[0])), 1.0))
        k = int(scale) + (1 if rng.random() < scale - int(scale) else 0)
        for _ in range(k):
            tt = t + (int(rng.integers(-jitter, jitter + 1)) if jitter > 0 else 0)
            out.append((int(np.clip(tt, 0, horizon - 1)), rt))
    out.sort(key=lambda z: z[0])
    return out


def departures_sha256(deps) -> str:
    return hashlib.sha256(json.dumps([[int(t), list(r)] for t, r in deps]).encode()).hexdigest()


# ------------------------------------------------------------------ MaxPressure with noisy detectors (E1)
def phase_pressures(sim, a: int, n_actions: int, noise_sd_veh: float = 0.0,
                    rng: np.random.Generator | None = None) -> np.ndarray:
    """nashgat.rule_based._phase_pressures, with optional Gaussian detector noise (SD in vehicles)
    added independently to every movement queue and every road count it reads. With
    noise_sd_veh = 0 it is identical to the original (tested)."""
    q = np.asarray(sim.queue_lengths(), dtype=float)
    count = np.asarray(sim.count, dtype=float)
    if noise_sd_veh > 0:
        q = q + rng.normal(0.0, noise_sd_veh, q.shape)
        count = count + rng.normal(0.0, noise_sd_veh, count.shape)
    out_load = np.zeros(sim.n_mov)
    for m, (_, r_out) in enumerate(sim.mov_key):
        out_load[m] = count[r_out] / sim.cap[r_out] * 10.0  # downstream occupancy proxy
    pressures = []
    for p in range(1, n_actions + 1):
        movs = sim.agent_phases[a][p]
        pressures.append(sum(q[m] - out_load[m] for m in movs))
    return np.array(pressures)


def file_sha256(p: Path, normalise_eol: bool = False) -> str:
    b = Path(p).read_bytes()
    return hashlib.sha256(b.replace(b"\r\n", b"\n") if normalise_eol else b).hexdigest()
