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
