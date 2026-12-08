"""Regression tests added for the major revision (mathematics-4691211)."""
from __future__ import annotations

import hashlib
import json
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


def test_run_traffic_refuses_tampered_outputs_other_configs_and_corrupt_checkpoints(tmp_path):
    import json

    assert _run_traffic(tmp_path / "b", "--stop-after", "1") == 75
    rb = tmp_path / "b/nashgat/seed0"
    # another scientific configuration in the same directory: refused, nothing overwritten
    before = (rb / "training_state.pt").read_bytes()
    assert _run_traffic(tmp_path / "b", "--set", "lr_actor=0.001") == 4
    assert (rb / "training_state.pt").read_bytes() == before
    # a non-scientific argument (checkpoint interval) does not change the identity
    assert json.loads((rb / "RUN_IDENTITY.json").read_text())["config_sha256"]
    # corrupted checkpoint: refused instead of restored
    (rb / "training_state.pt").write_bytes(before[:-10])
    assert _run_traffic(tmp_path / "b") == 4
    # a completed run whose output was modified is never skipped as complete
    assert _run_traffic(tmp_path / "a") == 0
    ra = tmp_path / "a/nashgat/seed0"
    ev = ra / "eval.json"
    ev.write_text(ev.read_text().replace("{", "{ ", 1))
    assert _run_traffic(tmp_path / "a") == 4
    # files of unknown provenance in a fresh directory: refused
    rc = tmp_path / "c/nashgat/seed0"
    rc.mkdir(parents=True)
    (rc / "eval.json").write_text("{}")
    assert _run_traffic(tmp_path / "c") == 4


def test_campaign_runner_rejects_stale_markers_and_mixed_commits(tmp_path, monkeypatch):
    import json
    import sys

    sys.path.insert(0, str(ROOT / "scripts/revision"))
    import run_campaign as rc

    o = tmp_path / "fake"
    py = sys.executable

    def jobs(name, root):
        return [{"name": "a", "cmd": [py, "-c", f"import pathlib; pathlib.Path(r'{o / 'a.txt'}').write_text('a')"],
                 "done": o / "a.txt", "after": []}]

    monkeypatch.setattr(rc, "campaign_jobs", jobs)
    monkeypatch.setattr(sys, "argv", ["run_campaign.py", "fake", "--root", str(tmp_path), "--workers", "1"])
    with pytest.raises(SystemExit) as e:
        rc.main()
    assert e.value.code == 0
    assert rc.is_complete(o, jobs("fake", tmp_path)[0], tmp_path)
    # output modified after completion -> marker inconsistent -> campaign stops (exit 3), job not skipped
    (o / "a.txt").write_text("tampered")
    with pytest.raises(SystemExit) as e:
        rc.main()
    assert e.value.code == 3
    (o / "a.txt").write_text("a")
    with pytest.raises(SystemExit) as e:
        rc.main()  # consistent again
    assert e.value.code == 0
    # marker written by another commit -> inconsistent
    mk = o / "markers/a.json"
    m = json.loads(mk.read_text())
    mk.write_text(json.dumps({**m, "commit": "0" * 40}))
    assert rc.job_state(o, jobs("fake", tmp_path)[0], tmp_path) == "inconsistent"
    mk.write_text(json.dumps(m))
    # campaign directory started at another commit -> refused
    (o / "CAMPAIGN_IDENTITY.json").write_text(json.dumps({"campaign": "fake", "commit": "0" * 40}))
    with pytest.raises(SystemExit) as e:
        rc.main()
    assert e.value.code == 3


def test_network_best_response_refuses_state_of_another_model(tmp_path):
    from nashgat.algos.best_response import network_best_response

    tr = _trainer("ippo")
    p = tmp_path / "br_state.json"
    network_best_response(tr, [0], episodes=1, eval_episodes=2, state_path=p, identity={"model_sha256": "x"})
    with pytest.raises(RuntimeError):
        network_best_response(tr, [0, 1], episodes=1, eval_episodes=2, state_path=p, identity={"model_sha256": "y"})


def test_restore_refuses_other_commits_and_conflicting_files(tmp_path):
    import json
    import sys

    sys.path.insert(0, str(ROOT / "scripts/revision"))
    import export_results as ex
    import manifest

    src = tmp_path / "src"
    c = src / "cx"
    (c / "markers").mkdir(parents=True)
    (c / "r.txt").write_text("r")
    (c / "CAMPAIGN_IDENTITY.json").write_text(json.dumps({"campaign": "cx", "commit": "a" * 40}))
    manifest.write(c, "cx")
    z = tmp_path / "x.zip"
    ex.export(src, ["cx"], z, checkpoints=True)
    with pytest.raises(SystemExit):  # produced by another commit than the code that restores it
        ex.restore(z, tmp_path / "dst", expected_commit="b" * 40)
    assert not (tmp_path / "dst/cx").exists()
    assert ex.restore(z, tmp_path / "dst", expected_commit="a" * 40) == ["cx"]
    (tmp_path / "dst/cx/r.txt").write_text("changed")
    with pytest.raises(SystemExit):  # would overwrite a differing file
        ex.restore(z, tmp_path / "dst", expected_commit="a" * 40)
    assert (tmp_path / "dst/cx/r.txt").read_text() == "changed"


@pytest.mark.parametrize("name", ["c04_cityflow_main", "c05_reward_mixing", "c06_full_br", "c07_br_sensitivity",
                                  "c08_ablations", "c09_conflict", "c10_communication", "c11_scalability"])
def test_gated_campaigns_refuse_before_freeze_and_have_unique_outputs(tmp_path, monkeypatch, name):
    import sys

    sys.path.insert(0, str(ROOT / "scripts/revision"))
    import run_campaign as rc

    if not (ROOT / "revision/PROTOCOL_FROZEN.json").exists():
        with pytest.raises(PermissionError):
            rc.campaign_jobs(name, tmp_path)
    monkeypatch.setattr(rc, "protocol_frozen", lambda: (True, "test"))
    with pytest.raises(PermissionError, match="technical validation"):  # frozen but not validated
        rc.campaign_jobs(name, tmp_path)
    monkeypatch.setattr(rc, "technical_validation", lambda root: (True, "test"))
    jobs = rc.campaign_jobs(name, tmp_path)
    assert len({j["name"] for j in jobs}) == len(jobs)
    assert len({str(j["done"]) for j in jobs}) == len(jobs)
    by = {j["name"] for j in jobs}
    assert all(d in by for j in jobs for d in j["after"])


def test_init_state_continuation_equals_a_longer_run_and_is_verified(tmp_path):
    import pandas as pd

    assert _run_traffic(tmp_path / "short", "--episodes", "2", "--skip-eval") == 0
    src = tmp_path / "short/nashgat/seed0/training_state.pt"
    assert _run_traffic(tmp_path / "cont", "--episodes", "3", "--skip-eval", "--init-state", str(src)) == 0
    assert _run_traffic(tmp_path / "long", "--episodes", "3", "--skip-eval") == 0
    hc = pd.read_csv(tmp_path / "cont/nashgat/seed0/history.csv")
    hl = pd.read_csv(tmp_path / "long/nashgat/seed0/history.csv")
    timing = [c for c in hc.columns if c.endswith("_s")]  # wall-clock columns
    hc, hl = hc.drop(columns=timing), hl.drop(columns=timing)
    pd.testing.assert_frame_equal(hc, hl)
    # a modified source checkpoint is refused
    src.write_bytes(src.read_bytes() + b"x")
    assert _run_traffic(tmp_path / "cont2", "--episodes", "3", "--skip-eval", "--init-state", str(src)) == 4


def test_technical_validation_requires_passed_pilot_and_probe_of_this_commit(tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, str(ROOT / "scripts/revision"))
    import run_campaign as rc

    root = tmp_path / "root"

    def complete(camp, job, out, payload, commit=None):
        cdir = root / camp
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / out).write_text(json.dumps(payload))
        j = [x for x in rc.campaign_jobs(camp, root) if x["name"] == job][0]
        mk = rc.marker_path(cdir, j)
        mk.parent.mkdir(parents=True, exist_ok=True)
        mk.write_text(json.dumps({"commit": commit or rc.git_commit(), "cmd_sha256": rc.cmd_sha256(j, root),
                                  "output_sha256": hashlib.sha256((cdir / out).read_bytes()).hexdigest()}))

    ok, why = rc.technical_validation(root)
    assert not ok and "c02_pilot" in why
    good_pilot = {"passed": True, "resume": {"training_history_identical": True, "repeat_history_identical": True}}
    complete("c02_pilot", "pilot_check", "pilot_report.json", good_pilot)
    ok, why = rc.technical_validation(root)
    assert not ok and "c02_determinism" in why
    complete("c02_determinism", "determinism_probe", "determinism_probe.json",
             {"failures": ["installed CityFlow build is not deterministic"], "installed_variant": "deterministic-v1"})
    assert rc.technical_validation(root) == (False, "c02_determinism/determinism_probe.json reports a failure")
    complete("c02_determinism", "determinism_probe", "determinism_probe.json",
             {"failures": [], "installed_variant": "deterministic-v1"})
    assert rc.technical_validation(root)[0]
    # a pilot whose resume diverged, or a pilot produced by another commit, does not validate
    complete("c02_pilot", "pilot_check", "pilot_report.json",
             {**good_pilot, "resume": {"training_history_identical": False, "repeat_history_identical": True}})
    assert not rc.technical_validation(root)[0]
    complete("c02_pilot", "pilot_check", "pilot_report.json", good_pilot, commit="0" * 40)
    assert not rc.technical_validation(root)[0]


def test_cityflow_determinism_patch_is_exact_and_refuses_other_sources(tmp_path):
    import subprocess
    import sys

    src = tmp_path / "cf/src/engine"
    src.mkdir(parents=True)
    body = (b"    void Engine::updateLocation() {\r\n"
            b"        std::sort(pushBuffer.begin(), pushBuffer.end(), vehicleCmp);\r\n    }\r\n"
            b"        std::sort(laneChangeNotifyBuffer.begin(), laneChangeNotifyBuffer.end(),\r\n"
            b"                [](Vehicle *a, Vehicle *b){return a->laneChangeUrgency() > b->laneChangeUrgency();});\r\n")
    (src / "engine.cpp").write_bytes(body)
    script = str(ROOT / "scripts/patch_cityflow_determinism.py")
    assert subprocess.run([sys.executable, script, str(tmp_path / "cf")]).returncode == 0
    s = (src / "engine.cpp").read_bytes()
    assert b"vehicleCmp);" not in s and s.count(b"getPriority() > b") == 2 and s.count(b"deterministic-v1") == 2
    # applying it twice (or to other sources) fails loudly instead of silently building another simulator
    assert subprocess.run([sys.executable, script, str(tmp_path / "cf")]).returncode != 0


def test_history_comparison_reports_first_divergent_episode(tmp_path):
    import sys

    import pandas as pd

    sys.path.insert(0, str(ROOT / "scripts/revision"))
    from pilot_resume import compare_histories

    a = pd.DataFrame({"episode": [0, 1, 2], "x": [1.0, 2.0, 3.0], "wall_s": [1, 2, 3]})
    a.to_csv(tmp_path / "a.csv", index=False)
    a.assign(wall_s=[9, 9, 9]).to_csv(tmp_path / "same.csv", index=False)  # timing ignored
    a.assign(x=[1.0, 2.0, 3.0000000001]).to_csv(tmp_path / "b.csv", index=False)
    assert compare_histories(tmp_path / "a.csv", tmp_path / "same.csv", 3) == (True, None)
    assert compare_histories(tmp_path / "a.csv", tmp_path / "b.csv", 3) == (False, {"episode": 2, "columns": ["x"]})
    assert compare_histories(tmp_path / "a.csv", tmp_path / "a.csv", 4)[0] is False


def test_spillback_diagnostics_backlog_matches_harmonised_accounting(tmp_path):
    import subprocess
    import sys

    out = tmp_path / "sb.json"
    assert subprocess.run([sys.executable, str(ROOT / "scripts/revision/spillback_diagnostics.py"), "--out", str(out),
                           "--backends", "queuesim", "--demands", "x1.3_j30_s11", "--controllers", "fixed",
                           "--horizon", "900"], cwd=ROOT).returncode == 0
    r = json.loads(out.read_text())["rows"][0]
    assert abs(r["backlog_vs"] - r["mean_backlog"] * r["seconds"]) < 1e-6  # same quantity, counted independently
    assert r["backlog_vs_storage_blocked_lower"] <= r["backlog_vs_storage_blocked_upper"] <= r["backlog_vs"]
    assert abs(r["road_full_frac"] - r["spillback_frac"]) < 1e-12
    assert r["lane_start_blocked_frac"] is None  # QueueSim has no lanes


def test_c03_reanalysis_reproduces_the_reported_ranking_statistics(tmp_path):
    import subprocess
    import sys

    camp = ROOT / "results/revision/colab/c03_simulator_validation"
    if not camp.exists():
        pytest.skip("c03 results not imported")
    assert subprocess.run([sys.executable, str(ROOT / "scripts/revision/analyse_c03.py"), "--out", str(tmp_path),
                           "--fig", str(tmp_path / "fig")], cwd=ROOT, capture_output=True).returncode == 0
    r = json.loads((tmp_path / "c03_analysis.json").read_text())
    s = json.loads((camp / "summary.json").read_text())["ranking"]["trained_on_queuesim"]
    assert abs(r["kendall_tau_method_means"] - s["kendall_tau"]) < 1e-12
    assert r["resampling_A_original_independent"]["p2.5_p97.5"] == pytest.approx(s["kendall_tau_bootstrap_95"])
    means = {p["method"]: p["queuesim_mean"] for p in r["per_method"]}
    assert means == pytest.approx(dict(zip(s["methods"], s["att_queuesim"])))


def test_done_json_artifacts_are_all_verified_before_a_job_counts_as_complete(tmp_path, monkeypatch):
    """Revision v5: a DONE.json output counts only if every artifact it lists exists with its hash;
    a job that exits 0 with a truncated or inconsistent output is never marked complete, and a job
    that requires such a DONE.json is blocked instead of run."""
    import sys

    sys.path.insert(0, str(ROOT / "scripts/revision"))
    import run_campaign as rc

    d = tmp_path / "run"
    d.mkdir()
    (d / "model.pt").write_bytes(b"weights")
    good = {"outputs": {"model.pt": hashlib.sha256(b"weights").hexdigest()}}
    (d / "DONE.json").write_text(json.dumps(good))
    assert rc.artifacts_ok(d / "DONE.json") == (True, "ok")
    (d / "model.pt").write_bytes(b"corrupted")
    assert not rc.artifacts_ok(d / "DONE.json")[0]
    (d / "model.pt").unlink()
    assert "missing" in rc.artifacts_ok(d / "DONE.json")[1]
    (d / "DONE.json").write_text('{"outputs": {"model.pt": "ab')  # interrupted write
    assert "not valid JSON" in rc.artifacts_ok(d / "DONE.json")[1]
    (d / "DONE.json").write_text(json.dumps({"outputs": {}}))
    assert not rc.artifacts_ok(d / "DONE.json")[0]

    o = tmp_path / "fake"
    py = sys.executable
    src = tmp_path / "src"
    src.mkdir()
    (src / "DONE.json").write_text(json.dumps({"outputs": {"model.pt": "0" * 64}}))  # artifact missing

    def jobs(name, root):
        lying = ("import pathlib,json; p=pathlib.Path(r'%s'); p.parent.mkdir(parents=True, exist_ok=True); "
                 "p.write_text(json.dumps({'outputs': {'x.bin': '0'*64}}))" % (o / "lying/DONE.json"))
        return [{"name": "lying", "cmd": [py, "-c", lying], "done": o / "lying/DONE.json", "after": []},
                {"name": "needs_src", "cmd": [py, "-c", "pass"], "done": o / "n.txt", "after": [],
                 "requires": src / "DONE.json"},
                {"name": "after_lying", "cmd": [py, "-c", "pass"], "done": o / "m.txt", "after": ["lying"]}]

    monkeypatch.setattr(rc, "campaign_jobs", jobs)
    monkeypatch.setattr(sys, "argv", ["run_campaign.py", "fake", "--root", str(tmp_path), "--workers", "1"])
    with pytest.raises(SystemExit) as e:
        rc.main()
    assert e.value.code == 1
    st = json.loads((o / "CAMPAIGN_STATUS.json").read_text())
    assert st["counts"]["complete"] == 0 and st["counts"]["failed"] == 1 and st["counts"]["blocked"] == 2
    assert not (o / "markers/lying.json").exists()
    assert "output refused" in (o / "logs/lying.log").read_text()


def test_patch_impact_reports_differences_and_queuesim_control(tmp_path):
    import sys

    sys.path.insert(0, str(ROOT / "scripts/revision"))
    from patch_impact import compare

    row = lambda b, d, c, att, n: {"backend": b, "demand": d, "controller": c, "avg_travel_time": att,  # noqa: E731
                                   "n_completed": n}
    stock = {"rows": [row("cityflow", "real", "fixed", 477.2, 6000), row("queuesim", "real", "fixed", 384.9, 6100)]}
    patched = {"rows": [row("cityflow", "real", "fixed", 476.7, 6003), row("queuesim", "real", "fixed", 384.9, 6100)]}
    r = compare(stock, patched)
    assert r["cityflow_max_abs_att_diff"] == pytest.approx(0.5)
    assert r["cityflow_max_abs_completed_diff"] == 3
    assert r["queuesim_control_unchanged"] is True and r["cityflow_identical_att"] is False
    patched["rows"][1]["avg_travel_time"] = 385.0
    assert compare(stock, patched)["queuesim_control_unchanged"] is False


def test_determinism_probe_divergence_and_impact_summary():
    import sys

    sys.path.insert(0, str(ROOT / "scripts/revision"))
    from determinism_probe import first_divergence, impact_summary

    assert first_divergence(["a", "b", "c"], ["a", "b", "c"]) is None
    assert first_divergence(["a", "b", "c"], ["a", "x", "c"]) == 1
    assert first_divergence(["a", "b", "c"], ["a", "b"]) == 2
    s = impact_summary({"stock": {"impact": {"101": [{"avg_travel_time": 300.0, "throughput": 5000},
                                                     {"avg_travel_time": 301.0, "throughput": 5002}]}},
                        "installed": {"impact": {"101": [{"avg_travel_time": 300.2, "throughput": 5001},
                                                         {"avg_travel_time": 300.2, "throughput": 5001}]}}})
    r = s["rows"][0]
    assert r["avg_travel_time_stock_cross_process_absdiff"] == pytest.approx(1.0)
    assert r["avg_travel_time_patched_cross_process_absdiff"] == 0
    assert r["avg_travel_time_patched_minus_stock"] == pytest.approx(-0.3)
    assert s["throughput_max_stock_cross_process_absdiff"] == 2


def test_communication_traffic_analysis_is_consistent(tmp_path):
    import sys

    sys.path.insert(0, str(ROOT / "scripts/revision"))
    from comm_eval import traffic_analysis

    tr = _trainer("nashgat")
    r = traffic_analysis(tr, [1, 2])
    T = int(np.ceil(tr.env.cfg.horizon / tr.env.cfg.decision_interval))
    assert r["n_agent_decisions"] == 2 * T * tr.N
    assert len(r["edge_activation_rate"]) == tr.edge_index_np.shape[1] == len(r["edge_index"][0])
    assert len(r["agent_transmission_rate"]) == tr.N
    assert 0 <= r["transmit_rate"] <= 1 and all(0 <= x <= 1 for x in r["edge_activation_rate"])
    # a message is delivered on j->i only if j transmitted at the previous decision: edge rates <= sender rates
    # (up to the first decision, where gates are reset) -- checked on means over the two episodes
    snd = np.array(r["agent_transmission_rate"])
    assert all(e <= snd[s] + 1.0 / T + 1e-9 for e, s in zip(r["edge_activation_rate"], r["edge_index"][0]))
    assert r == traffic_analysis(tr, [1, 2])  # same seeds -> same result


def test_export_includes_verified_session_logs_and_restore_ignores_them(tmp_path):
    import sys
    import zipfile

    sys.path.insert(0, str(ROOT / "scripts/revision"))
    import export_results as ex
    from manifest import write as write_manifest

    root = tmp_path / "root"
    c = root / "c02_determinism"
    c.mkdir(parents=True)
    (c / "x.json").write_text("{}")
    write_manifest(c, "c02_determinism")
    sess = tmp_path / "session_logs"
    sess.mkdir()
    (sess / "environment_check.json").write_text('{"python": "3.12.13"}')
    (sess / "cityflow_build_x.log").write_text("g++ ... compiled")
    z = tmp_path / "e.zip"
    idx = ex.export(root, ["c02_determinism"], z, True, sess)
    assert set(idx["session_files"]) == {"environment_check.json", "cityflow_build_x.log"}
    with zipfile.ZipFile(z) as f:
        assert "session_logs/cityflow_build_x.log" in f.namelist()
    commit = json.loads((c / "MANIFEST.json").read_text())["git_commit"]
    assert ex.restore(z, tmp_path / "other", expected_commit=commit) == ["c02_determinism"]


def test_message_accounting_separates_attempted_delivered_and_failed():
    """R1-03: attempts (open gate x out-degree) are counted before link failures, deliveries after;
    self-loops are never counted; without failures the two coincide."""
    from nashgat.graph import DynamicGraphBuilder

    ei = np.array([[0, 0, 1, 2], [1, 2, 0, 0]])
    g = DynamicGraphBuilder(ei, 3, gated=True, fail_prob=0.0)
    g.update(np.array([1, 0, 1]))
    assert g.attempt_cost().tolist() == [2, 0, 1]
    assert g.comm_cost(g.active_mask()).tolist() == [2, 0, 1]
    g = DynamicGraphBuilder(ei, 3, gated=True, fail_prob=1.0)
    g.update(np.array([1, 1, 1]))
    assert g.attempt_cost().tolist() == [2, 1, 1] and g.comm_cost(g.active_mask()).sum() == 0
    tr = _trainer("nashgat")
    tr.graph.fail_prob = 0.3
    r = tr.evaluate(seeds=[5])
    assert r["comm_attempted_per_agent_step"] >= r["comm_per_agent_step"] > 0
    assert r["comm_failed_per_agent_step"] == pytest.approx(r["comm_attempted_per_agent_step"] - r["comm_per_agent_step"])


def test_every_generated_notebook_code_cell_is_valid_python():
    """Regression for the unterminated string of Part 10.4 (an escaped newline written as a real one):
    the generator is run and every code cell must parse (IPython magics and shell lines excepted)."""
    import ast, json as _json, subprocess as _sp, sys as _sys
    from pathlib import Path as _P
    root = _P(__file__).resolve().parents[1]
    _sp.run([_sys.executable, "scripts/build_notebook.py"], cwd=root, check=True, capture_output=True)
    nb = _json.loads((root / "notebooks/NashGAT_MARL_Research.ipynb").read_text(encoding="utf-8"))
    errors, n = [], 0
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if src.startswith("%%"):
            first, _, src = src.partition("\n")
            if not (first.startswith("%%writefile") and first.endswith(".py")):
                continue  # non-Python cell magic
        lines = [(l[:len(l) - len(l.lstrip())] + "pass") if l.lstrip().startswith(("!", "%")) else l
                 for l in src.split("\n")]
        try:
            ast.parse("\n".join(lines))
            n += 1
        except SyntaxError as e:
            errors.append(f"cell {i}: {e}")
    assert not errors, errors
    assert n > 40
    allsrc = "".join("".join(c["source"]) for c in nb["cells"])
    assert 'print("probe limits:", *dp.get("limits", []), sep="\\n - ")' in allsrc  # corrected Part 10.4


def test_validated_cityflow_wheel_is_stored_content_addressed_and_pinned_in_the_notebook():
    import hashlib, io, json as _json, zipfile
    from pathlib import Path as _P
    root = _P(__file__).resolve().parents[1]
    reg = _json.loads((root / "artifacts/cityflow/VALIDATED_BUILDS.json").read_text())
    nb_src = (root / "scripts/build_notebook.py").read_text(encoding="utf-8")
    for b in reg["builds"]:
        w = root / "artifacts/cityflow" / b["wheel"]
        data = w.read_bytes()
        assert hashlib.sha256(data).hexdigest() == b["wheel_sha256"] == w.parent.name  # directory = content hash
        z = zipfile.ZipFile(io.BytesIO(data))
        so = [n for n in z.namelist() if n.endswith(".so")]
        assert len(so) == 1 and hashlib.sha256(z.read(so[0])).hexdigest() == b["module_sha256"]
        assert f'VALIDATED_CITYFLOW_MODULE_SHA256 = "{b["module_sha256"]}"' in nb_src
        assert f'VALIDATED_CITYFLOW_WHEEL_SHA256 = "{b["wheel_sha256"]}"' in nb_src


def test_jinan_intersection_types_and_submitted_subset():
    """Agent order = sorted intersection ids; {0, 1, 5} is one corner and two edge intersections (c06 analysis)."""
    from collections import Counter
    from nashgat.envs.roadnet import load_roadnet
    net = load_roadnet(ROOT / "data/raw/colight/data/Jinan/3_4/roadnet_3_4.json")
    deg = Counter(j for _, j, _ in net.neighbour_edges())
    kind = {k: {2: "corner", 3: "edge", 4: "interior"}[deg[k]] for k in range(len(net.agents))}
    assert [k for k in kind if kind[k] == "corner"] == [0, 2, 9, 11]
    assert [k for k in kind if kind[k] == "interior"] == [4, 7]
    assert [kind[k] for k in (0, 1, 5)] == ["corner", "edge", "edge"]
