"""Train one (method, seed) on the traffic game and run all evaluations.

Outputs (under --out/<method>/seed<k>/):
  config.json         algorithm, environment and command-line configuration
  history.csv         per-episode training log
  training_state.pt   resumable training state (networks, optimisers, every RNG stream)
  model.pt            actor/critic checkpoint after training
  eval.json           nominal + robustness + transfer evaluations
  attention.npz       GAT attention weights at a few time steps (GAT actors only)
  nashconv.json       approximate best-response exploitability
  br_state.json       per-agent best-response progress (revision protocol; resumable)
  DONE.json           completion marker, written atomically LAST, with the SHA-256 of every
                      output above: a run is complete if and only if DONE.json exists

Every stage is resumable: after an interruption the same command continues where it
stopped (training from training_state.pt; evaluation and best response are skipped if
their output exists; the network best response resumes at the next agent).

Evaluation protocols:
  --eval-protocol legacy  submitted paper: unseeded evaluation episodes, best response on
                          --br-agents with unpaired evaluation (used for reproduction only);
  --eval-protocol crn     revision: evaluation episode e of every condition runs under a
                          fixed seed (common random numbers across methods and between a
                          baseline and its deviations); --br-agents all for the network-wide
                          best response with paired, per-agent confidence intervals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nashgat.algos.best_response import network_best_response, sampled_nash_conv  # noqa: E402
from nashgat.algos.mappo import MAPPOTrainer, make_config  # noqa: E402
from nashgat.envs.traffic_env import TrafficMAEnv, default_env_config  # noqa: E402
from nashgat.utils import set_seed  # noqa: E402

EXIT_STOPPED = 75  # --stop-after: deliberate interruption (resume tests)
EXIT_IDENTITY = 4  # existing outputs/checkpoint belong to another commit, configuration or are corrupted
# arguments that do not change any result (bit-exact resume makes the checkpoint interval irrelevant)
NON_SCIENTIFIC_ARGS = {"out", "checkpoint_every", "stop_after", "device", "init_state", "init_actor"}
# (the paths of --init-state/--init-actor are machine-specific; their SHA-256 enters the identity instead)


def git_commit() -> str:
    import subprocess

    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def git_dirty() -> bool | None:
    """True if a tracked file differs from the commit: the commit hash then does not identify the code."""
    import subprocess

    try:
        return bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                            text=True, stderr=subprocess.DEVNULL).strip())
    except Exception:
        return None


def run_identity(cfg, env_cfg, args) -> dict:
    """What a run's outputs depend on: the code commit and the full scientific configuration."""
    conf = {"algo": asdict(cfg), "env": asdict(env_cfg),
            "args": {k: v for k, v in sorted(vars(args).items()) if k not in NON_SCIENTIFIC_ARGS}}
    conf["env"] = {k: v for k, v in conf["env"].items() if k not in ("roadnet", "flow")}  # machine paths
    conf["env"]["roadnet_file"] = Path(env_cfg.roadnet).name
    conf["env"]["flow_file"] = Path(env_cfg.flow).name
    blob = json.dumps(conf, sort_keys=True, default=str).encode()
    ident = {"commit": git_commit(), "dirty": git_dirty(), "config_sha256": hashlib.sha256(blob).hexdigest()}
    if env_cfg.backend == "cityflow":  # the simulator build is part of what the outputs depend on
        from nashgat.envs.cityflow_backend import simulator_build

        ident["simulator"] = simulator_build()
    return ident


def refuse(msg: str) -> None:
    print(json.dumps({"status": "refused", "reason": msg}), flush=True)
    sys.exit(EXIT_IDENTITY)


def check_done(out: Path, ident: dict) -> bool:
    """True if the run is complete AND consistent; exits (status 4) if DONE.json is inconsistent."""
    p = out / "DONE.json"
    if not p.exists():
        return False
    done = json.loads(p.read_text())
    if done.get("identity") != ident:
        refuse(f"{out}: DONE.json was produced with {done.get('identity')}, current is {ident}; "
               "use a new output directory (results from different commits/configurations are never mixed)")
    bad = [f for f, h in done.get("outputs", {}).items() if not (out / f).exists() or sha256(out / f) != h]
    if bad:
        refuse(f"{out}: outputs changed or missing after completion: {bad}")
    return True


def atomic_json(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def atomic_text(text: str, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def evaluate_suite(tr: MAPPOTrainer, args) -> dict:
    res = {}
    base = tr.env.cfg
    crn = args.eval_protocol == "crn"

    def ev(n, cond_idx, env=None, greedy=False, trainer=None):
        t = trainer or tr
        if crn:
            seeds = [args.eval_seed_base + 1000 * cond_idx + e for e in range(n)]
            return t.evaluate(env=env, greedy=greedy, seeds=seeds)
        return t.evaluate(n, greedy=greedy, env=env)

    res["nominal_stochastic"] = ev(args.eval_episodes, 0)
    res["nominal_greedy"] = ev(1, 1, greedy=True)
    if args.skip_robustness:
        return res
    nr = args.robust_eval_episodes or args.eval_episodes
    # observation noise
    res["obs_noise_0.1"] = ev(nr, 2, env=TrafficMAEnv(replace(base, obs_noise_std=0.1, seed=7)))
    # communication failures (each active message lost w.p. 0.3)
    old = tr.graph.fail_prob
    tr.graph.fail_prob = 0.3
    res["comm_fail_0.3"] = ev(nr, 3)
    tr.graph.fail_prob = old
    # demand changes: other published Jinan flow files and a seeded +30% perturbation
    for i, fv in enumerate(("2000", "2500")):
        cfg = default_env_config(ROOT, "jinan", fv, horizon=base.horizon, backend=base.backend)
        res[f"flow_{fv}"] = ev(nr, 4 + i, env=TrafficMAEnv(cfg))
    res["demand_x1.3"] = ev(nr, 6,
                            env=TrafficMAEnv(replace(base, demand_scale=1.3, departure_jitter=30, seed=11)))
    # agent failures: two controllers fall back to a fixed-time plan
    res["agent_fail_2"] = ev(nr, 7, env=TrafficMAEnv(replace(base, failed_agents=[4, 7])))
    # zero-shot transfer to the larger Hangzhou 4x4 network (actor weights only)
    hz = TrafficMAEnv(default_env_config(ROOT, "hangzhou", "real", horizon=base.horizon, backend=base.backend))
    tr_hz = MAPPOTrainer(hz, replace(tr.cfg, critic="local"), seed=tr.seed)
    tr_hz.actor.load_state_dict(tr.actor.state_dict())
    res["transfer_hangzhou"] = ev(nr, 8, trainer=tr_hz)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=250)
    ap.add_argument("--horizon", type=int, default=3600)
    ap.add_argument("--eval-episodes", type=int, default=3)
    ap.add_argument("--robust-eval-episodes", type=int, default=0,
                    help="episodes per robustness/transfer condition (0 = same as --eval-episodes)")
    ap.add_argument("--eval-protocol", default="legacy", choices=["legacy", "crn"])
    ap.add_argument("--eval-seed-base", type=int, default=20_000)
    ap.add_argument("--br-episodes", type=int, default=20)
    ap.add_argument("--br-eval-episodes", type=int, default=5)
    ap.add_argument("--br-agents", default="0,1,5", help="comma list, or 'all' (network-wide; crn protocol)")
    ap.add_argument("--skip-br", action="store_true")
    ap.add_argument("--skip-robustness", action="store_true")
    ap.add_argument("--skip-eval", action="store_true", help="training only (resume tests)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    ap.add_argument("--out", default=str(ROOT / "results/traffic"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--backend", default="queuesim", choices=["queuesim", "cityflow"],
                    help="simulator; 'cityflow' fails if CityFlow is not importable (no silent fallback)")
    ap.add_argument("--checkpoint-every", type=int, default=10,
                    help="save a resumable training state every k episodes (0 = only at the end)")
    ap.add_argument("--city", default="jinan", choices=["jinan", "hangzhou", "newyork"])
    ap.add_argument("--flow", default="real", help="flow variant of the city (e.g. real, 2000, 2500)")
    ap.add_argument("--env-set", nargs="*", default=[],
                    help="environment overrides key=value (e.g. demand_scale=1.5 departure_jitter=30)")
    ap.add_argument("--init-state", default="",
                    help="continue training from another run's verified training_state.pt (e.g. 250 -> 1000 episodes)")
    ap.add_argument("--init-actor", default="",
                    help="initialise the actor from a verified model.pt (fine-tuning after transfer)")
    ap.add_argument("--stop-after", type=int, default=0,
                    help="testing hook: exit with status 75 once a checkpoint with >= k episodes is saved")
    args = ap.parse_args()
    torch.set_num_threads(1)
    set_seed(args.seed)
    overrides = {}
    for kv in args.set:
        k, v = kv.split("=")
        cur = getattr(make_config(args.method), k)
        overrides[k] = (v.lower() == "true") if isinstance(cur, bool) else type(cur)(v)
    cfg = make_config(args.method, episodes=args.episodes, **overrides)
    label = args.method + (f"_{args.tag}" if args.tag else "")
    cfg = replace(cfg, name=label)
    out = Path(args.out) / label / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    env_cfg = default_env_config(ROOT, args.city, args.flow, horizon=args.horizon, seed=args.seed,
                                 backend=args.backend)
    env_over = {}
    for kv in args.env_set:
        k, v = kv.split("=")
        cur = getattr(env_cfg, k)
        env_over[k] = (v.lower() == "true") if isinstance(cur, bool) else type(cur)(v)
    env = TrafficMAEnv(replace(env_cfg, **env_over))
    if args.city != "jinan" and not args.skip_robustness:
        refuse("the robustness suite (Jinan flow variants, transfer to Hangzhou) is defined for Jinan only; "
               "use --skip-robustness with --city " + args.city)
    ident = run_identity(cfg, env.cfg, args)
    if args.backend == "cityflow":
        from nashgat.envs.cityflow_backend import REQUIRED_VARIANT

        if ident["simulator"]["cityflow_variant"] != REQUIRED_VARIANT:
            refuse(f"CityFlow build is {ident['simulator']['cityflow_variant']}, {REQUIRED_VARIANT} is required "
                   "(heap-address-dependent vehicle ordering breaks resume; scripts/install_cityflow.sh)")
    for src_arg in ("init_state", "init_actor"):  # the source file is part of the run's identity
        if getattr(args, src_arg):
            src = Path(getattr(args, src_arg))
            src_done = src.parent / "DONE.json"
            if not src_done.exists():
                refuse(f"--{src_arg.replace('_', '-')} {src}: the source run is not complete (no DONE.json)")
            src_rec = json.loads(src_done.read_text())
            if (src_rec.get("identity") or {}).get("commit") != ident["commit"]:
                refuse(f"--{src_arg.replace('_', '-')} {src}: produced by commit "
                       f"{(src_rec.get('identity') or {}).get('commit')}, current code is {ident['commit']}")
            rec = src_rec["outputs"].get(src.name)
            if rec is None or sha256(src) != rec:
                refuse(f"--{src_arg.replace('_', '-')} {src}: hash does not match the source DONE.json")
            ident[f"{src_arg}_sha256"] = rec
    if check_done(out, ident):
        print(json.dumps({"label": label, "seed": args.seed, "status": "already complete (verified)"}), flush=True)
        return
    # every partial output in this directory must come from the same commit and configuration
    idp = out / "RUN_IDENTITY.json"
    if idp.exists():
        if json.loads(idp.read_text()) != ident:
            refuse(f"{out}: partial outputs were produced with {json.loads(idp.read_text())}, current is {ident}")
    else:
        stale = [p.name for p in out.iterdir() if p.is_file()]
        if stale:
            refuse(f"{out}: files without RUN_IDENTITY.json ({stale[:5]}): unknown provenance")
        atomic_json(ident, idp)
    tr = MAPPOTrainer(env, cfg, seed=args.seed, device=args.device)
    atomic_json({"algo": asdict(cfg), "env": asdict(env.cfg), "args": vars(args), "identity": ident},
                out / "config.json")
    timings = {}

    # ---- stage 1: training (resumable; the checkpoint is verified before it is restored)
    state_path = out / "training_state.pt"
    hash_path = out / "training_state.sha256"
    if state_path.exists():
        if not hash_path.exists() or hash_path.read_text().strip() != sha256(state_path):
            refuse(f"{state_path}: checkpoint hash missing or wrong (corrupted or interrupted write); "
                   "delete the run directory to restart this run")
        done = tr.load_training_state(state_path)
        if tr.loaded_identity != ident:
            refuse(f"{state_path}: checkpoint identity {tr.loaded_identity} differs from {ident}")
        print(json.dumps({"label": label, "seed": args.seed, "resumed_at_episode": done}), flush=True)

    def checkpoint() -> None:
        tr.save_training_state(state_path, identity=ident)
        atomic_text(sha256(state_path), hash_path)

    if not state_path.exists() and args.init_state:  # continuation of a verified earlier run
        done = tr.load_training_state(args.init_state)
        if done >= args.episodes:
            refuse(f"--init-state has {done} episodes, nothing to continue to {args.episodes}")
        checkpoint()
        print(json.dumps({"label": label, "seed": args.seed, "continued_from_episode": done}), flush=True)
    elif not state_path.exists() and args.init_actor:  # fine-tuning: actor weights only
        tr.actor.load_state_dict(torch.load(args.init_actor, map_location=tr.device, weights_only=False)["actor"])
    k = args.checkpoint_every or args.episodes
    while len(tr.history) < args.episodes:
        tr.train(min(args.episodes, len(tr.history) + k))
        checkpoint()
        atomic_csv(pd.DataFrame(tr.history), out / "history.csv")
        if args.stop_after and len(tr.history) >= args.stop_after and len(tr.history) < args.episodes:
            print(json.dumps({"label": label, "seed": args.seed, "stopped_at_episode": len(tr.history)}), flush=True)
            sys.exit(EXIT_STOPPED)
    timings["train_s"] = float(sum(h["wall_s"] for h in tr.history))  # includes episodes before a resume
    atomic_csv(pd.DataFrame(tr.history), out / "history.csv")
    tr.save(out / "model.pt.tmp")
    os.replace(out / "model.pt.tmp", out / "model.pt")
    outputs = ["RUN_IDENTITY.json", "config.json", "history.csv", "model.pt", "training_state.pt",
               "training_state.sha256"]

    # ---- stage 2: evaluation suite (skipped if already written)
    if not args.skip_eval:
        if not (out / "eval.json").exists():
            t1 = time.time()
            ev = evaluate_suite(tr, args)
            ev["train_time_s"] = timings["train_s"]
            ev["eval_time_s"] = time.time() - t1
            ev["n_actor_params"] = sum(p.numel() for p in tr.actor.parameters())
            ev["eval_protocol"] = args.eval_protocol
            atomic_json(ev, out / "eval.json")
        ev = json.loads((out / "eval.json").read_text())
        timings["eval_s"] = ev["eval_time_s"]
        outputs.append("eval.json")
        if cfg.actor_encoder == "gat":
            if not (out / "attention.npz").exists():
                if args.eval_protocol == "crn":
                    tr.seed_episode(args.eval_seed_base + 999_000)
                b = tr.rollout(record_attention_steps=(60, 180, 300))
                np.savez(out / "attention.tmp.npz", **{f"t{t}_edges": v[0] for t, v in b["attention"].items()},
                         **{f"t{t}_alpha": v[1] for t, v in b["attention"].items()},
                         **{f"t{t}_eattr": b["eattr"][t] for t in b["attention"]})
                os.replace(out / "attention.tmp.npz", out / "attention.npz")
            outputs.append("attention.npz")

        # ---- stage 3: best response (network protocol resumes per agent)
        if not args.skip_br:
            if not (out / "nashconv.json").exists():
                t2 = time.time()
                if args.br_agents == "all" or args.eval_protocol == "crn":
                    agents = list(range(tr.N)) if args.br_agents == "all" else [int(a) for a in args.br_agents.split(",")]
                    nc = network_best_response(tr, agents, episodes=args.br_episodes,
                                               eval_episodes=args.br_eval_episodes,
                                               state_path=out / "br_state.json",
                                               identity={**ident, "model_sha256": sha256(out / "model.pt")})
                else:
                    nc = sampled_nash_conv(tr, [int(a) for a in args.br_agents.split(",")],
                                           episodes=args.br_episodes, eval_episodes=args.br_eval_episodes)
                nc["time_s_this_session"] = time.time() - t2
                atomic_json(nc, out / "nashconv.json")
            nc = json.loads((out / "nashconv.json").read_text())
            timings["br_s"] = nc.get("time_s", nc.get("time_s_this_session"))
            outputs.append("nashconv.json")
            if (out / "br_state.json").exists():
                outputs.append("br_state.json")

    # ---- completion marker, written last and atomically
    atomic_json({"label": label, "seed": args.seed, "identity": ident, "backend": args.backend,
                 "episodes": len(tr.history),
                 "eval_protocol": args.eval_protocol, "timings_s": timings,
                 "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "outputs": {f: sha256(out / f) for f in outputs}}, out / "DONE.json")
    att = None
    if (out / "eval.json").exists():
        att = json.loads((out / "eval.json").read_text())["nominal_stochastic"]["avg_travel_time"]
    print(json.dumps({"label": label, "seed": args.seed, "train_time_s": round(timings["train_s"]), "att": att}),
          flush=True)


if __name__ == "__main__":
    main()
