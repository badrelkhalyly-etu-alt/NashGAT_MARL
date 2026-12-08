"""Technical tests of campaign c12_operating_regimes (no simulation is run: no environment is stepped)."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/revision"))
DATA = ROOT / "data/raw/colight/data/Jinan/3_4/roadnet_3_4.json"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="benchmark data not downloaded")

import analyse_c12 as A  # noqa: E402
import regime_eval as R  # noqa: E402
import regimes_design as D  # noqa: E402


# ------------------------------------------------------------------ design
def test_design_is_fixed_and_matches_the_preregistration():
    drawn = D.failure_placements(0)
    assert {k: v for k, v in D.FAILURES.items() if k != 2} == drawn and D.FAILURES[2] == [[4, 7]]
    conds = D.all_conditions()
    names = [c["name"] for c in conds]
    assert len(conds) == 20 and len(set(names)) == 20 and D.REFERENCE in names
    assert [len(D.conditions(e)) for e in D.EXPERIMENTS] == [5, 10, 5]
    assert D.EVAL_SEEDS == list(range(90_000, 90_010))
    assert D.METHODS[0] == "nashgat" and len(D.METHODS) == 5 and "gnn_mappo" not in D.METHODS
    pre = " ".join((ROOT / "revision/C12_PREREGISTRATION.md").read_text(encoding="utf-8").split())
    for n in names:
        assert f"`{n}`" in pre, n
    for s in ("90000–90009", "≤ −5 s", "120 tests", "114 tests", "2000 resamples", "default_rng(0)"):
        assert s in pre, s
    assert len({D.condition_sha256(c) for c in conds}) == 20
    import run_campaign as rc

    assert rc.C12_SOURCE_COMMIT == D.SOURCE_COMMIT


def test_directional_demand_reduces_to_the_package_transformation_and_scales_one_axis():
    from nashgat.envs.roadnet import expand_departures, load_flows
    from nashgat.envs.traffic_env import default_env_config, transform_departures

    deps = expand_departures(load_flows(default_env_config(ROOT, "jinan", "real").flow))
    assert {D.road_heading(r[0]) for _, r in deps} == {0, 1, 2, 3}
    for f in (1.0, 1.3, 1.5):
        a = transform_departures(deps, f, 30, np.random.default_rng(5), 3600)
        b = D.transform_departures_by_axis(deps, {str(h): f for h in range(4)}, 30, np.random.default_rng(5), 3600)
        assert a == b
    for ax, dirs in D.DEMAND_AXIS.items():
        out = D.transform_departures_by_axis(deps, {str(d): 1.5 for d in dirs}, 30, np.random.default_rng(1), 3600)
        n_axis = sum(D.road_heading(r[0]) in dirs for _, r in deps)
        n_out_axis = sum(D.road_heading(r[0]) in dirs for _, r in out)
        assert sum(D.road_heading(r[0]) not in dirs for _, r in out) == len(deps) - n_axis  # others untouched
        assert abs(n_out_axis / n_axis - 1.5) < 0.05
        assert all(0 <= t < 3600 for t, _ in out)


def test_regime_env_records_the_simulated_vehicle_list_without_changing_it():
    """Construction only (QueueSim object built, never stepped)."""
    from dataclasses import replace

    from nashgat.envs.roadnet import expand_departures, load_flows
    from nashgat.envs.traffic_env import default_env_config, transform_departures

    base = default_env_config(ROOT, "jinan", "real", horizon=3600)
    c = next(x for x in D.conditions("E4") if x["name"] == "demand_x1.3")
    e1 = R.condition_env(base, c, 90_003)
    assert e1.cfg == replace(base, demand_scale=1.3, departure_jitter=30, seed=90_003)
    want = transform_departures(expand_departures(load_flows(base.flow)), 1.3, 30, np.random.default_rng(90_003), 3600)
    assert e1.departures_used == want  # the package's own transformation, drawn from the episode seed
    e3 = R.condition_env(base, c, 90_003)
    assert D.departures_sha256(e1.departures_used) == D.departures_sha256(e3.departures_used)
    assert D.departures_sha256(R.condition_env(base, c, 90_004).departures_used) != D.departures_sha256(e1.departures_used)
    nom = R.condition_env(base, D.all_conditions()[0], 90_000)
    assert len(nom.departures_used) == 6295
    wd = next(x for x in D.conditions("E4") if x["name"] == "demand_WE_x1.5")
    assert 1.15 < len(R.condition_env(base, wd, 90_000).departures_used) / 6295 < 1.30


def test_maxpressure_noise_free_equals_the_package_rule_and_noise_is_seeded():
    from nashgat.rule_based import _phase_pressures

    class Sim:
        n_mov = 4
        mov_key = [(0, 1), (1, 2), (2, 3), (3, 0)]
        cap = np.array([10, 20, 10, 40])
        count = np.array([3, 7, 1, 12])
        agent_phases = [[[], [0, 1], [2, 3]]]

        def queue_lengths(self):
            return np.array([2.0, 5.0, 0.0, 4.0])

    class Env:
        sim = Sim()
        n_actions = 2

    np.testing.assert_allclose(D.phase_pressures(Sim(), 0, 2), _phase_pressures(Env(), 0))
    a = D.phase_pressures(Sim(), 0, 2, 4.0, np.random.default_rng([90_000, 7]))
    b = D.phase_pressures(Sim(), 0, 2, 4.0, np.random.default_rng([90_000, 7]))
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, _phase_pressures(Env(), 0))


# ------------------------------------------------------------------ provenance
def test_provenance_checks_pass_on_this_tree_and_refuse_changes(tmp_path):
    man = R.load_manifest()
    R.check_environment(man, simulator=False)
    assert man["source_commit"] == D.SOURCE_COMMIT and len(man["runs"]) == 50
    assert man["simulator"]["cityflow_module_sha256"].startswith("a48c3476")
    # a modified, added or removed package file is refused
    fake = tmp_path / "tree"
    shutil.copytree(ROOT / "nashgat", fake / "nashgat", ignore=shutil.ignore_patterns("__pycache__"))
    R.check_code(man, fake)
    f = fake / "nashgat/algos/mappo.py"
    f.write_bytes(f.read_bytes() + b"\n# changed\n")
    with pytest.raises(R.ProvenanceError):
        R.check_code(man, fake)
    shutil.copy2(ROOT / "nashgat/algos/mappo.py", f)
    (fake / "nashgat/extra.py").write_text("x = 1\n")
    with pytest.raises(R.ProvenanceError):
        R.check_code(man, fake)


def test_source_run_must_be_listed_complete_of_the_source_commit_and_unmodified(tmp_path):
    run = tmp_path / "nashgat" / "seed0"
    run.mkdir(parents=True)
    (run / "model.pt").write_bytes(b"weights")
    (run / "config.json").write_text("{}")
    h = {f: D.file_sha256(run / f) for f in ("model.pt", "config.json")}
    sim = {"cityflow_variant": "deterministic-v1", "cityflow_module_sha256": "a" * 64}
    man = {"source_commit": D.SOURCE_COMMIT, "simulator": sim, "runs": {"nashgat/seed0": h}}
    done = {"identity": {"commit": D.SOURCE_COMMIT, "simulator": sim}, "outputs": dict(h)}
    with pytest.raises(R.ProvenanceError):
        R.check_source_run(run, man)  # no DONE.json
    (run / "DONE.json").write_text(json.dumps(done))
    R.check_source_run(run, man)
    (run / "DONE.json").write_text(json.dumps({**done, "identity": {"commit": "0" * 40, "simulator": sim}}))
    with pytest.raises(R.ProvenanceError):
        R.check_source_run(run, man)
    (run / "DONE.json").write_text(json.dumps(done))
    (run / "model.pt").write_bytes(b"other weights")
    with pytest.raises(R.ProvenanceError):
        R.check_source_run(run, man)
    with pytest.raises(R.ProvenanceError):
        R.check_source_run(tmp_path / "ippo" / "seed0", man)  # not listed


# ------------------------------------------------------------------ checkpointing
def test_conditions_resume_individually_and_done_lists_every_output(tmp_path):
    import run_campaign as rc

    calls = []

    def ep(cond, seed):
        calls.append((cond["name"], seed))
        return {"avg_travel_time": 300.0 + seed % 7, "departures_sha256": "x"}

    res = R.run_conditions(tmp_path, "E1", "src", ep, log=lambda m: None)
    assert len(calls) == 50 and set(res) == {c["name"] for c in D.conditions("E1")}
    calls.clear()
    R.run_conditions(tmp_path, "E1", "src", ep, log=lambda m: None)
    assert calls == []  # everything reused
    (tmp_path / "conditions/noise_0.2.json").write_text('{"truncated')
    rec = json.loads((tmp_path / "conditions/noise_0.3.json").read_text())
    rec["episodes"] = rec["episodes"][:4]
    (tmp_path / "conditions/noise_0.3.json").write_text(json.dumps(rec))
    res = R.run_conditions(tmp_path, "E1", "src", ep, log=lambda m: None)
    assert sorted({c for c, _ in calls}) == ["noise_0.2", "noise_0.3"] and len(calls) == 20
    calls.clear()
    R.run_conditions(tmp_path, "E1", "another model", ep, log=lambda m: None)
    assert len(calls) == 50  # another source never reuses these results
    R.finish(tmp_path, res, {"x": 1})
    assert rc.artifacts_ok(tmp_path / "DONE.json")[0]
    assert len(json.loads((tmp_path / "DONE.json").read_text())["outputs"]) == 6
    (tmp_path / "conditions/noise_0.json").write_text("{}")
    assert not rc.artifacts_ok(tmp_path / "DONE.json")[0]


# ------------------------------------------------------------------ campaign
def _source_gate(parent: Path, pilot_ok=True, commit=D.SOURCE_COMMIT):
    src = parent / f"commit_{D.SOURCE_COMMIT[:12]}"
    for camp, job, out, payload in (
            ("c02_pilot", "pilot_check", "pilot_report.json",
             {"passed": pilot_ok, "resume": {"training_history_identical": True, "repeat_history_identical": True}}),
            ("c02_determinism", "determinism_probe", "determinism_probe.json",
             {"failures": [], "installed_variant": "deterministic-v1"})):
        c = src / camp
        (c / "markers").mkdir(parents=True, exist_ok=True)
        (c / out).write_text(json.dumps(payload))
        (c / "CAMPAIGN_IDENTITY.json").write_text(json.dumps({"campaign": camp, "commit": commit}))
        (c / "markers" / f"{job}.json").write_text(json.dumps(
            {"commit": commit, "output_sha256": hashlib.sha256((c / out).read_bytes()).hexdigest()}))
    return src


def test_c12_campaign_is_gated_on_the_source_validation_and_lists_its_jobs(tmp_path):
    import run_campaign as rc

    root = tmp_path / "commit_aaaaaaaaaaaa"
    with pytest.raises(PermissionError):
        rc.campaign_jobs(D.CAMPAIGN, root)  # no source directory
    _source_gate(tmp_path, pilot_ok=False)
    with pytest.raises(PermissionError):
        rc.campaign_jobs(D.CAMPAIGN, root)
    _source_gate(tmp_path, commit="0" * 40)
    with pytest.raises(PermissionError):
        rc.campaign_jobs(D.CAMPAIGN, root)
    src = _source_gate(tmp_path)
    jobs = rc.campaign_jobs(D.CAMPAIGN, root)
    assert len(jobs) == 153 and len({j["name"] for j in jobs}) == 153 and len({str(j["done"]) for j in jobs}) == 153
    assert [j["name"] for j in jobs[:2]] == ["reg_E1_rules", "reg_E1_nashgat_s0"]
    assert [j["name"].split("_")[1] for j in jobs] == ["E1"] * 51 + ["E3"] * 51 + ["E4"] * 51
    assert all(str(r).startswith(str(src / "c04_cityflow_main/runs")) for j in jobs for r in rc._requires(j))
    assert all(str(j["done"]).startswith(str(root / D.CAMPAIGN)) for j in jobs)
    # the command identity abstracts both the campaign root and the source directory
    h = rc.cmd_sha256(jobs[1], root)
    moved = tmp_path / "elsewhere" / "commit_aaaaaaaaaaaa"
    _source_gate(tmp_path / "elsewhere")
    assert rc.cmd_sha256(rc.campaign_jobs(D.CAMPAIGN, moved)[1], moved) == h


def test_command_identity_of_existing_campaigns_is_unchanged(tmp_path):
    import run_campaign as rc

    root = tmp_path / f"commit_{D.SOURCE_COMMIT[:12]}"  # c07 runs in the source commit's own directory
    job = rc._br(root / "c04_cityflow_main/runs/ippo/seed0", str(root / "c07_br_sensitivity/x"), 50, 1, name="b")
    old = [str(x).replace(str(root), "<ROOT>").replace("\\", "/") for x in job["cmd"][1:]]
    assert rc.cmd_sha256(job, root) == hashlib.sha256(json.dumps(old).encode()).hexdigest()


# ------------------------------------------------------------------ analysis
def _synthetic(shift_noise05=-12.0, bad_vehicle=False):
    rng = np.random.default_rng(0)
    base = {"nashgat": 330, "ippo": 312, "mappo": 335, "mix_mappo": 310, "mix_gat_mappo": 311}
    data = {"learned": {}, "rules": {}, "identities": [{"source_commit": D.SOURCE_COMMIT,
                                                        "preregistration_sha256": "p"}]}
    for c in D.all_conditions():
        n = c["name"]
        for m in D.METHODS:
            for s in D.SEEDS:
                att = base[m] + rng.normal(0, 1.5)
                if n == "noise_0.5":
                    att += 40 if m != "nashgat" else 40 + shift_noise05 - 18  # NashGAT 30 s better than others
                eps = [{"avg_travel_time": att + rng.normal(0, 1), "throughput": 6000, "J_sum": -1.0,
                        "avg_queue_per_intersection": 1.0, "n_entry_backlog": 0, "comm_per_agent_step": 0.5,
                        "departures_sha256": f"{n}-{e}"} for e in range(10)]
                data["learned"].setdefault(m, {}).setdefault(s, {})[n] = eps
        data["rules"][n] = {p: [{"avg_travel_time": 340.0 + (20 if n == "noise_0.5" else 0) + e * 0.1,
                                 "throughput": 6000, "J_sum": -1.0, "avg_queue_per_intersection": 1.0,
                                 "n_entry_backlog": 0, "departures_sha256": f"{n}-{e}"} for e in range(10)]
                            for p in D.RULES}
    if bad_vehicle:
        data["rules"]["fail_10"]["maxpressure"][3]["departures_sha256"] = "other"
    return data


def test_analysis_is_complete_holm_corrected_and_applies_the_preregistered_rules():
    man = {"source_commit": D.SOURCE_COMMIT, "preregistration_sha256": "p"}
    out = A.analyse(_synthetic(), man)
    assert len(out["P_absolute"]) == 120 and len(out["S_degradation"]) == 114
    assert sum(out["counts_P"].values()) == 120
    idx = {(t["condition"], t["vs"]): t for t in out["P_absolute"]}
    assert idx[("noise_0.5", "ippo")]["class"] == "better_practical"
    assert idx[("noise_0", "ippo")]["class"] == "worse"
    assert idx[("noise_0.5", "mappo")]["class"] == "better_practical"
    assert all(a["specific_to_nashgat"] for a in out["attribution"] if a["condition"] == "noise_0.5")
    cx = out["crossover"]["E1_noise_sd"]["ippo"]
    assert cx["crossover_level"] == 0.5 and cx["significantly_worse_at"] == [0.0, 0.1, 0.2, 0.3]
    assert 0.3 < cx["interpolated_sign_change"] < 0.5 and cx["bootstrap_share_with_sign_change"] == 1.0
    assert out["crossover"]["E3_n_failed"]["ippo"]["crossover_level"] is None
    # an advantage NOT shared over MAPPO is labelled not specific
    d = _synthetic()
    for s in D.SEEDS:
        for e in d["learned"]["mappo"][s]["noise_0.5"]:
            e["avg_travel_time"] -= 40
    out2 = A.analyse(d, man)
    a = [x for x in out2["attribution"] if x["condition"] == "noise_0.5" and x["vs"] == "ippo"][0]
    assert a["specific_to_nashgat"] is False and a["mappo_vs_comparator"]["diff"] < 0


def test_analysis_refuses_results_whose_controllers_simulated_different_vehicles():
    with pytest.raises(A.IntegrityError):
        A.analyse(_synthetic(bad_vehicle=True), {"source_commit": D.SOURCE_COMMIT, "preregistration_sha256": "p"})
    with pytest.raises(A.IntegrityError):
        A.analyse(_synthetic(), {"source_commit": D.SOURCE_COMMIT, "preregistration_sha256": "other"})
