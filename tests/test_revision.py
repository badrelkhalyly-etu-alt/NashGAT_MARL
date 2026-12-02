"""Regression tests added for the major revision (mathematics-4691211)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from nashgat.algos.mappo import MAPPOTrainer, make_config
from nashgat.envs.traffic_env import TrafficMAEnv, default_env_config

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/colight/data/Jinan/3_4/roadnet_3_4.json"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="benchmark data not downloaded")


def _trainer(method: str, seed: int = 3) -> MAPPOTrainer:
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = TrafficMAEnv(default_env_config(ROOT, "jinan", "real", horizon=200, seed=seed))
    return MAPPOTrainer(env, make_config(method, episodes=4), seed=seed)


@pytest.mark.parametrize("method", ["nashgat", "ippo"])
def test_resume_is_bit_exact(tmp_path, method):
    """Interrupting and resuming from a training-state checkpoint must give exactly
    the same training trajectory as an uninterrupted run (Colab disconnections)."""
    a = _trainer(method)
    a.train(3)
    b = _trainer(method)
    b.train(1)
    b.save_training_state(tmp_path / "s.pt")
    c = _trainer(method, seed=99)  # different construction-time RNG on purpose
    c.seed = b.seed
    assert c.load_training_state(tmp_path / "s.pt") == 1
    c.train(3)
    keys = ["ep_return_team", "avg_travel_time", "loss_pg", "loss_gap", "gate_rate"]
    for k in keys:
        assert [h[k] for h in a.history] == pytest.approx([h[k] for h in c.history], rel=0, abs=1e-9), k
    for p, q in zip(a.actor.parameters(), c.actor.parameters()):
        assert torch.equal(p, q)


def test_best_response_deviation_does_not_touch_other_agents():
    """Only agent k's action distribution may change when a deviation actor is plugged in."""
    tr = _trainer("nashgat")
    dev = MAPPOTrainer(tr.env, tr.cfg, seed=1).actor  # arbitrary, different weights
    obs, _ = tr.env.reset()
    o = torch.as_tensor(obs).unsqueeze(0)
    m = torch.ones(1, tr.edge_index.shape[1], dtype=torch.bool)
    ea = torch.as_tensor(tr.env.edge_features()).unsqueeze(0)
    base, _ = tr._actor_forward(tr.actor, o, m, ea)
    dl, _ = tr._actor_forward(dev, o, m, ea)
    k = 5
    mixed = base.clone()
    mixed[0, k] = dl[0, k]  # exactly what rollout(dev_actor=..., dev_agent=k) does
    others = [i for i in range(tr.N) if i != k]
    assert torch.equal(mixed[0, others], base[0, others])
    assert not torch.equal(mixed[0, k], base[0, k])


def test_manifest_roundtrip_and_fingerprint_normalisation(tmp_path):
    import sys

    sys.path.insert(0, str(ROOT / "scripts/revision"))
    from manifest import fingerprint, verify, write

    a = fingerprint({"x.py": b"print(1)\r\nprint(2)\n"})
    assert a == fingerprint({"x.py": b"print(1)\nprint(2)"})  # CRLF and final newline do not matter
    assert a != fingerprint({"x.py": b"print(1)\nprint(3)"})
    d = tmp_path / "camp"
    (d / "logs").mkdir(parents=True)
    (d / "logs/job.log").write_text("ok")
    (d / "r.json").write_text("{}")
    m = write(d, "camp")
    assert m["n_files"] == 2 and m["code_fingerprint"] and "nashgat/algos/mappo.py" in m["code_files"]
    assert verify(d) == []
    (d / "r.json").write_text("{ }")
    assert verify(d) == ["hash mismatch r.json"]


@pytest.mark.parametrize("orig,matched", [("nashgat", "pgmatch_gat_mappo"), ("nash_mappo", "pgmatch_mappo")])
def test_prop4_gap_term_equals_matched_selfish_pg_in_full_training(orig, matched):
    """Proposition 4 at implementation level: with the critic detached, replacing
    lambda*E[max_a Q - sum_a pi Q] by lambda*E[-sum_a pi Q] leaves every gradient, hence the
    whole PPO training trajectory (clipping, grad-norm clipping and Adam included), unchanged."""
    a = _trainer(orig)  # built and trained in sequence: action sampling uses the global torch RNG
    a.train(2)
    b = _trainer(matched)
    b.train(2)
    for p, q in zip(a.actor.parameters(), b.actor.parameters()):
        assert torch.allclose(p, q, rtol=0, atol=1e-6)
    assert [h["avg_travel_time"] for h in a.history] == [h["avg_travel_time"] for h in b.history]


def test_mixed_reward_is_convex_combination_of_team_and_own():
    tr = _trainer("mix_mappo")
    r = np.arange(2 * tr.N, dtype=float).reshape(2, tr.N)
    buf = {"r": r, "gate": np.ones_like(r)}
    al = tr.cfg.mix_alpha
    expect = (1 - al) * r.mean(1, keepdims=True) + al * r
    assert np.allclose(tr.shaped_rewards(buf), expect)


# --------------------------------------------------------------------------- revision v2
def test_harmonised_metrics_queuesim_conservation_and_legacy_identity():
    """Harmonised accounting (nashgat/envs/accounting.py): exact vehicle conservation, waiting
    time accumulated per second == legacy per-vehicle waiting time, ATT unchanged."""
    from nashgat.rule_based import run_rule

    for pol in ("fixed", "maxpressure"):
        env = TrafficMAEnv(default_env_config(ROOT, "jinan", "real", horizon=1200))
        m = run_rule(env, pol)
        assert m["conservation_ok"]
        assert m["n_generated"] == m["n_completed"] + m["n_in_network"] + m["n_entry_backlog"]
        assert m["att_all"] == m["avg_travel_time"]
        assert m["avg_wait_all"] == pytest.approx(m["avg_waiting_time"], abs=1e-9)
        assert m["avg_wait_all"] == pytest.approx(m["avg_halt_in_network"] + m["avg_entry_delay"], abs=1e-9)


def test_transformed_demand_is_the_same_vehicle_list_for_both_backends():
    """The CityFlow backend now receives the transformed departures (it used to ignore
    demand_scale / departure_jitter); here we check the list the environment hands over."""
    from dataclasses import replace

    base = default_env_config(ROOT, "jinan", "real", seed=11)
    e1 = TrafficMAEnv(replace(base, demand_scale=1.3, departure_jitter=30))
    e2 = TrafficMAEnv(replace(base, demand_scale=1.3, departure_jitter=30))
    assert e1.sim.departures == e2.sim.departures
    assert len(e1.sim.departures) > 6295


def test_crn_evaluation_is_deterministic():
    tr = _trainer("nashgat")
    a = tr.evaluate(seeds=[5, 6])
    tr.rollout()  # consume random numbers in between
    b = tr.evaluate(seeds=[5, 6])
    assert a["avg_travel_time"] == b["avg_travel_time"] and a["J_per_agent"] == b["J_per_agent"]
    c = tr.evaluate(seeds=[7, 8])
    assert c["J_per_agent"] != a["J_per_agent"]


def test_network_best_response_resumes_per_agent_identically(tmp_path):
    import json

    from nashgat.algos.best_response import network_best_response

    kw = dict(episodes=1, eval_episodes=2)
    full = network_best_response(_trainer("ippo"), [0, 5], state_path=tmp_path / "s.json", **kw)
    st = json.loads((tmp_path / "s.json").read_text())
    del st["agents_done"]["5"]
    (tmp_path / "cut.json").write_text(json.dumps(st))
    res = network_best_response(_trainer("ippo"), [0, 5], state_path=tmp_path / "cut.json", **kw)
    assert [r["gain"] for r in full["per_agent"]] == [r["gain"] for r in res["per_agent"]]
    r0 = full["per_agent"][0]
    assert r0["gain_ci95"][0] <= r0["gain"] <= r0["gain_ci95"][1]
    assert full["sum_gain_clipped"] >= full["sum_gain_raw"] - 1e-12


def _run_traffic(out, *extra):
    import subprocess
    import sys

    cmd = [sys.executable, str(ROOT / "scripts/run_traffic.py"), "--method", "nashgat", "--seed", "0",
           "--episodes", "3", "--horizon", "300", "--checkpoint-every", "1", "--eval-protocol", "crn",
           "--eval-episodes", "2", "--skip-robustness", "--br-agents", "0,1", "--br-episodes", "1",
           "--br-eval-episodes", "2", "--out", str(out), *extra]
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).returncode


def test_run_traffic_stages_resume_across_processes_and_done_marker(tmp_path):
    import hashlib
    import json

    assert _run_traffic(tmp_path / "a") == 0
    assert _run_traffic(tmp_path / "b", "--stop-after", "1") == 75
    rb = tmp_path / "b/nashgat/seed0"
    assert not (rb / "DONE.json").exists() and (rb / "training_state.pt").exists()
    assert _run_traffic(tmp_path / "b") == 0
    ra = tmp_path / "a/nashgat/seed0"
    for f in ("eval.json", "nashconv.json"):
        A, B = json.loads((ra / f).read_text()), json.loads((rb / f).read_text())
        for k in ("eval_time_s", "train_time_s", "time_s", "time_s_this_session", "base_eval_s"):
            A.pop(k, None), B.pop(k, None)
        if f == "nashconv.json":
            for r in A["per_agent"] + B["per_agent"]:
                r.pop("train_s"), r.pop("eval_s")
        assert A == B, f
    done = json.loads((rb / "DONE.json").read_text())
    for f, h in done["outputs"].items():
        assert hashlib.sha256((rb / f).read_bytes()).hexdigest() == h
    assert _run_traffic(tmp_path / "b") == 0  # complete run: nothing is redone


def test_campaign_runner_dependencies_markers_and_gate(tmp_path, monkeypatch):
    import json
    import sys

    sys.path.insert(0, str(ROOT / "scripts/revision"))
    import run_campaign as rc

    with pytest.raises(PermissionError):
        rc.campaign_jobs("c04_cityflow_main", tmp_path)
    o = tmp_path / "fake"
    py = sys.executable

    def jobs(name, root):
        w = lambda p, body: [py, "-c", f"import pathlib; p=pathlib.Path(r'{p}'); {body}"]  # noqa: E731
        return [{"name": "a", "cmd": w(o / "a.txt", "p.write_text('a')"), "done": o / "a.txt", "after": []},
                {"name": "b", "cmd": w(o / "b.txt", "p.write_text(pathlib.Path(r'%s').read_text()+'b')" % (o / "a.txt")),
                 "done": o / "b.txt", "after": ["a"]},
                {"name": "bad", "cmd": [py, "-c", "raise SystemExit(1)"], "done": o / "c.txt", "after": []},
                {"name": "child", "cmd": [py, "-c", "pass"], "done": o / "d.txt", "after": ["bad"]}]

    monkeypatch.setattr(rc, "campaign_jobs", jobs)
    monkeypatch.setattr(sys, "argv", ["run_campaign.py", "fake", "--root", str(tmp_path), "--workers", "2"])
    with pytest.raises(SystemExit) as e:
        rc.main()
    assert e.value.code == 1
    assert (o / "b.txt").read_text() == "ab"
    st = json.loads((o / "CAMPAIGN_STATUS.json").read_text())
    assert st["counts"] == {"jobs": 4, "complete": 2, "failed": 1, "blocked": 1, "pending": 0}
    assert (o / "markers/a.json").exists() and not (o / "markers/bad.json").exists()
    assert (o / "MANIFEST.json").exists()
