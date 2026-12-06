"""c11_scalability: the audit and the headline numbers recompute from the imported results (no simulation)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/revision"))
C11 = ROOT / "results/revision/colab/commit_128ae4c022/c11_scalability"
pytestmark = pytest.mark.skipif(not (C11 / "MANIFEST.json").exists(), reason="c11 results not imported")


def test_audit_passes():
    import analyse_c11 as A
    a = A.audit()
    assert a["ok"], a["problems"][:5]
    assert a["checks"]["benchmarks ran alone (no other job overlapping)"]
    assert a["checks"]["n_scheduled_vehicles"] == {"hangzhou": 2983.0, "newyork": 10675.0}


def test_headline_numbers():
    import analyse_c11 as A
    hz = A.analyse_hangzhou(np.random.default_rng(0))
    assert hz["ranking"][0] == "ippo"
    assert round(hz["profiles"]["nashgat"]["att"]["mean"], 1) == 327.1
    assert hz["nashgat_vs"]["ippo"]["welch_ci95"][0] > 0
    tr = A.analyse_transfer()
    assert all(abs(v["mean_change"]) < 1 for v in tr["seed_set_check_hangzhou"].values())
    assert tr["between_methods"]["newyork"]["nashgat_minus_ippo"]["welch_ci95"][0] > 0
    ft = A.analyse_finetune(tr)
    assert ft["summary"]["ippo"]["change_finetuned_minus_zero_shot"]["t_ci95"][1] < 0
    assert ft["summary"]["nashgat"]["change_finetuned_minus_zero_shot"]["t_ci95"][0] > 0
    c = A.analyse_costs()
    assert c["critic_params_vs_agents"]["mappo"]["params_per_added_agent"] == 4224
    assert c["critic_params_vs_agents"]["nashgat"]["params"]["newyork"] == 36361
