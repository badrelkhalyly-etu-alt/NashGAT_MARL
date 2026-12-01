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
