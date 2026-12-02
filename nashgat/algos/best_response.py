"""Approximate best-response learning and empirical exploitability for the traffic game.

For a trained joint policy pi and an agent k, a deviation policy pi_k' (same
architecture and information as pi_k, initialised from pi_k) is trained with PPO
on agent k's individual reward while every other agent keeps pi_-k frozen. Then

    delta_k = J_k(pi_k', pi_-k) - J_k(pi)

is estimated from independent evaluation episodes. Because pi_k' is only an
approximate best response, delta_k estimates a LOWER bound on agent k's true
exploitability within the policy class.

Two protocols are provided:
  * `sampled_nash_conv` / `approximate_best_response`: the submitted paper's protocol
    (agents 0, 1, 5; unpaired evaluation). Kept unchanged for reproduction.
  * `network_best_response`: the revision protocol (all agents, paired evaluation under
    common random numbers, per-agent confidence intervals, resumable per agent).
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Categorical

from .mappo import MAPPOTrainer


class _ValueNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 2 * hidden), nn.ReLU(), nn.Linear(2 * hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _discounted(r: np.ndarray, gamma: float) -> float:
    return float((gamma ** np.arange(len(r)) * r).sum())


def estimate_J(tr: MAPPOTrainer, agent: int, n_episodes: int, dev_actor=None) -> list[float]:
    out = []
    for _ in range(n_episodes):
        b = tr.rollout(dev_actor=dev_actor, dev_agent=agent if dev_actor is not None else None)
        out.append(_discounted(b["r"][:, agent], tr.cfg.gamma))
    return out


def _train_deviation(tr: MAPPOTrainer, agent: int, episodes: int, lr: float):
    """PPO fine-tuning of a copy of the shared actor, used for agent `agent` only, on that
    agent's own reward while all other agents keep the frozen joint policy."""
    cfg, dev = tr.cfg, tr.device
    dev_actor = copy.deepcopy(tr.actor)
    vnet = _ValueNet(tr.N * tr.D + 1, cfg.hidden).to(dev)
    opt_a = torch.optim.Adam(dev_actor.parameters(), lr=lr)
    opt_v = torch.optim.Adam(vnet.parameters(), lr=1e-3)
    curve = []
    for ep in range(episodes):
        b = tr.rollout(dev_actor=dev_actor, dev_agent=agent)
        T = b["r"].shape[0]
        obs_all = torch.as_tensor(np.concatenate([b["obs"], b["last_obs"][None]]), device=dev)
        tf_all = torch.as_tensor(np.append(b["tfeat"], b["last_tfeat"]), dtype=torch.float32, device=dev)
        g_in = torch.cat([obs_all.reshape(T + 1, -1), tf_all.unsqueeze(-1)], -1)
        with torch.no_grad():
            v = vnet(g_in).cpu().numpy()
        r = b["r"][:, agent]
        adv = np.zeros(T)
        last = 0.0
        for t in reversed(range(T)):
            delta = r[t] + cfg.gamma * v[t + 1] - v[t]
            last = delta + cfg.gamma * cfg.gae_lambda * last
            adv[t] = last
        ret = torch.as_tensor(adv + v[:-1], dtype=torch.float32, device=dev)
        adv_t = torch.as_tensor((adv - adv.mean()) / (adv.std() + 1e-8), dtype=torch.float32, device=dev)
        obs = obs_all[:-1]
        masks = torch.as_tensor(b["mask"], device=dev)
        ea = torch.as_tensor(b["eattr"], device=dev)
        act = torch.as_tensor(b["act"][:, agent], device=dev)
        gate = torch.as_tensor(b["gate"][:, agent], dtype=torch.float32, device=dev)
        old_logp = torch.as_tensor(b["logp"][:, agent], device=dev)
        for _ in range(cfg.epochs):
            for idx in torch.randperm(T).chunk(cfg.minibatches):
                logits, gl = tr._actor_forward(dev_actor, obs[idx], masks[idx], ea[idx])
                dist = Categorical(logits=logits[:, agent])
                logp = dist.log_prob(act[idx])
                ent = dist.entropy()
                if gl is not None:
                    gd = Bernoulli(logits=gl[:, agent])
                    logp = logp + gd.log_prob(gate[idx])
                ratio = torch.exp(logp - old_logp[idx])
                pg = -torch.min(ratio * adv_t[idx], torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv_t[idx]).mean()
                loss = pg - cfg.ent_coef * ent.mean()
                opt_a.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(dev_actor.parameters(), cfg.max_grad_norm)
                opt_a.step()
                lv = ((vnet(g_in[:-1][idx]) - ret[idx]) ** 2).mean()
                opt_v.zero_grad()
                lv.backward()
                opt_v.step()
        curve.append(_discounted(r, cfg.gamma))
    return dev_actor, curve


def approximate_best_response(tr: MAPPOTrainer, agent: int, episodes: int = 20, eval_episodes: int = 5,
                              lr: float = 5e-4, seed: int = 0) -> dict:
    """Submitted-paper protocol (random-number call order unchanged)."""
    torch.manual_seed(seed)
    base_J = estimate_J(tr, agent, eval_episodes)
    dev_actor, curve = _train_deviation(tr, agent, episodes, lr)
    br_J = estimate_J(tr, agent, eval_episodes, dev_actor=dev_actor)
    gain = np.array(br_J).mean() - np.array(base_J).mean()
    se = np.sqrt(np.var(br_J, ddof=1) / len(br_J) + np.var(base_J, ddof=1) / len(base_J)) if eval_episodes > 1 else np.nan
    return {"agent": agent, "J_base": float(np.mean(base_J)), "J_br": float(np.mean(br_J)), "gain": float(gain),
            "gain_se": float(se), "train_curve": curve}


def sampled_nash_conv(tr: MAPPOTrainer, agents: list[int], **kw) -> dict:
    res = [approximate_best_response(tr, k, seed=tr.seed * 100 + k, **kw) for k in agents]
    gains = np.array([r["gain"] for r in res])
    return {"agents": agents, "per_agent": res, "nash_conv_sampled": float(np.maximum(gains, 0).sum()),
            "nash_conv_sampled_raw": float(gains.sum())}


# ----------------------------------------------------------------- revision protocol
def episode_returns(tr: MAPPOTrainer, seeds: list[int], dev_actor=None, dev_agent: int | None = None) -> np.ndarray:
    """Discounted return of every agent, one episode per seed -> array (len(seeds), N).
    Episode e runs under tr.seed_episode(seeds[e]) (common random numbers), so a baseline
    and a deviation evaluated on the same seeds are paired."""
    out = []
    for s in seeds:
        tr.seed_episode(s)
        b = tr.rollout(dev_actor=dev_actor, dev_agent=dev_agent)
        disc = tr.cfg.gamma ** np.arange(b["r"].shape[0])
        out.append((disc[:, None] * b["r"]).sum(0))
    return np.asarray(out)


def _t95(df: int) -> float:
    from scipy import stats

    return float(stats.t.ppf(0.975, df)) if df > 0 else float("nan")


def network_best_response(tr: MAPPOTrainer, agents: list[int], episodes: int = 20, eval_episodes: int = 20,
                          eval_seed_base: int = 50_000, lr: float = 5e-4, state_path=None,
                          identity: dict | None = None, dev_seed_offset: int = 0) -> dict:
    """Approximate best response for every agent in `agents` (revision protocol).

    * Separate episodes: deviation training uses its own random stream; evaluation uses
      `eval_episodes` fresh seeds shared by the baseline and every deviation (paired, CRN).
    * No model selection: the last iterate of the deviation is evaluated.
    * `dev_seed_offset` selects an independent deviation-training stream (second initialisation of
      the best-response learner for the budget-sensitivity study); 0 is the default protocol.
    * Per agent: paired gain delta_k = mean_e [J_k(pi_k', pi_-k; e) - J_k(pi; e)] with a
      t-interval over evaluation episodes (uncertainty of the evaluation of THIS model and
      THIS deviation only; seed-to-seed variation is assessed across training runs).
    * Each agent's result is a pure function of (model, k, seeds) and is saved as soon as
      it is computed, so an interrupted run resumes at the next agent with identical results.
    Sums are reported raw (estimate of the sum of per-agent lower bounds) and clipped at 0
    per agent (biased upwards). Neither is a certificate of exploitability.
    """
    seeds = [eval_seed_base + e for e in range(eval_episodes)]
    st = {"agents_done": {}, "base_J": None, "seeds": seeds, "episodes": episodes, "lr": lr,
          "identity": identity or {}, "dev_seed_offset": dev_seed_offset}
    if state_path is not None and Path(state_path).exists():
        prev = json.loads(Path(state_path).read_text())
        same = (prev.get("seeds") == seeds and prev.get("episodes") == episodes and prev.get("lr") == lr
                and prev.get("identity", {}) == (identity or {})
                and prev.get("dev_seed_offset", 0) == dev_seed_offset)
        if not same:  # never combine agents computed for another model, commit or protocol
            raise RuntimeError(f"{state_path} belongs to another model/commit/protocol: "
                               f"{prev.get('identity')} vs {identity}; delete it to recompute")
        st = prev

    def _save():
        if state_path is not None:
            tmp = Path(str(state_path) + ".tmp")
            tmp.write_text(json.dumps(st))
            tmp.replace(state_path)

    if st["base_J"] is None:
        t0 = time.perf_counter()
        st["base_J"] = episode_returns(tr, seeds).tolist()
        st["base_eval_s"] = time.perf_counter() - t0
        _save()
    base = np.asarray(st["base_J"])
    for k in agents:
        if str(k) in st["agents_done"]:
            continue
        t0 = time.perf_counter()
        # deviation-training stream, disjoint from evaluation (offset 0 = default protocol)
        tr.seed_episode(10_000_000 + 1000 * tr.seed + k + 100_000_000 * dev_seed_offset)
        dev_actor, curve = _train_deviation(tr, k, episodes, lr)
        t1 = time.perf_counter()
        brJ = episode_returns(tr, seeds, dev_actor=dev_actor, dev_agent=k)
        d = brJ[:, k] - base[:, k]
        n = len(d)
        se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        others = (brJ.sum(1) - brJ[:, k]) - (base.sum(1) - base[:, k])
        st["agents_done"][str(k)] = {
            "agent": k, "J_base": float(base[:, k].mean()), "J_br": float(brJ[:, k].mean()), "gain": float(d.mean()),
            "gain_se_paired": se,
            "gain_ci95": [float(d.mean() - _t95(n - 1) * se), float(d.mean() + _t95(n - 1) * se)],
            "gain_se_unpaired": float(np.sqrt(brJ[:, k].var(ddof=1) / n + base[:, k].var(ddof=1) / n))
            if n > 1 else float("nan"),
            "others_J_change": float(others.mean()),  # externality of the deviation on the other agents
            "train_curve": curve, "train_s": t1 - t0, "eval_s": time.perf_counter() - t1}
        _save()
    per = [st["agents_done"][str(k)] for k in agents]
    gains = np.array([r["gain"] for r in per])
    ses = np.array([r["gain_se_paired"] for r in per])
    return {"protocol": "network_br_v1", "dev_seed_offset": dev_seed_offset, "agents": list(agents), "n_agents_total": tr.N, "br_episodes": episodes,
            "eval_episodes": eval_episodes, "eval_seeds": seeds, "per_agent": per,
            "sum_gain_raw": float(gains.sum()),
            "sum_gain_raw_se_indep": float(np.sqrt((ses ** 2).sum())),  # treats agents' errors as independent
            "sum_gain_clipped": float(np.maximum(gains, 0).sum()),
            "mean_gain_per_agent": float(gains.mean()),
            "n_agents_ci_above_zero": int(sum(r["gain_ci95"][0] > 0 for r in per)),
            "base_eval_s": st.get("base_eval_s"),
            "time_s": float((st.get("base_eval_s") or 0) + sum(r["train_s"] + r["eval_s"] for r in per))}
