"""CityFlow smoke test: one full 3600 s episode on the original Jinan 3x4 files with
FixedTime and MaxPressure, through the repository's CityFlowBackend, plus the same
controllers on QueueSim for a first side-by-side reading. Writes a JSON report."""
from __future__ import annotations

import json, platform, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nashgat.envs.traffic_env import TrafficMAEnv, default_env_config  # noqa: E402
from nashgat.rule_based import run_rule  # noqa: E402


def main(out: str = "results/revision/cityflow_smoke.json") -> None:
    import cityflow  # fails loudly if CityFlow is missing: no silent fallback
    rep = {"python": platform.python_version(), "platform": platform.platform(), "runs": []}
    for backend in ("cityflow", "queuesim"):
        for pol in ("fixed", "maxpressure"):
            env = TrafficMAEnv(default_env_config(ROOT, "jinan", "real", backend=backend))
            t0 = time.perf_counter()
            r = run_rule(env, pol)
            r.update(backend=backend, controller=pol, sim_seconds=int(env.sim.t),
                     decisions=int(env.steps), wall_s=round(time.perf_counter() - t0, 2))
            rep["runs"].append(r)
            print(json.dumps(r))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
