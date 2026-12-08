"""Checks of the c09_conflict audit and analysis (no simulation; reads the imported results)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/revision"))
CAMP = ROOT / "results/revision/colab/commit_128ae4c022/c09_conflict"
pytestmark = pytest.mark.skipif(not (CAMP / "MANIFEST.json").exists(), reason="c09 results not imported")


@pytest.fixture(scope="module")
def res():
    import analyse_c09 as A

    a = A.audit()
    D = A.load()
    return A, a, D, A.analyse(D)


def test_audit_passes(res):
    _, a, _, _ = res
    assert a["ok"], a["problems"]
    c = a["checks"]
    assert c["output_hashes_verified"] == 185 and c["markers_verified"] == 40
    assert c["configs_equal_to_c04_except_demand"] == 20 and c["br_bound_to_own_model"] == 20
    assert c["br_records_consistent"] == 20 and c["agent_best_responses"] == 240


def test_one_demand_realisation_per_seed_shared_by_methods(res):
    _, a, _, _ = res
    by_seed = a["checks"]["scheduled_vehicles_by_seed"]
    assert len(by_seed) == 5 and all(len(v) == 1 for v in by_seed.values())


def test_headline_numbers(res):
    _, _, _, o = res
    P = o["per_method"]
    assert round(P["ippo"]["att9"]["mean"], 2) == 378.82
    assert round(P["mix_mappo"]["att9"]["mean"], 2) == 383.54
    assert round(P["nashgat"]["att9"]["mean"], 2) == 447.49
    assert round(P["mappo"]["att9"]["mean"], 2) == 508.86
    assert round(P["nashgat"]["clip9"]["mean"], 2) == 57.13 and round(P["mappo"]["clip9"]["mean"], 2) == 149.18
    assert round(P["nashgat"]["raw9"]["mean"], 2) == -9.58


def test_reading_rule_of_the_plan(res):
    _, _, _, o = res
    r = o["reading"]
    assert r["att_better_than_mappo_practical"] and r["raw_br_lower_than_mappo"]
    assert not r["att_better_than_mixmappo_practical"] and not r["raw_br_lower_than_mixmappo"]
    assert not r["specific_benefit_under_rule"]


def test_gini_and_did_helpers():
    import analyse_c09 as A

    assert A.gini([1, 1, 1, 1]) == 0.0
    assert A.gini([0, 0, 0, 4]) == pytest.approx(0.75)
    d = A.did([10, 11, 12], [0, 1, 2], [5, 6, 7], [0, 1, 2])
    assert d["did"] == pytest.approx(5.0)
