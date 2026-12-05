"""c07_br_sensitivity: the audit and the headline numbers recompute from the imported results (no simulation)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/revision"))
CAMP = ROOT / "results/revision/colab/commit_128ae4c022/c07_br_sensitivity"
pytestmark = pytest.mark.skipif(not (CAMP / "MANIFEST.json").exists(), reason="c07 results not imported")


def test_c07_audit_passes_and_counts_match_the_protocol():
    import analyse_c07 as A
    a = A.audit()
    assert a["ok"], a["problems"][:5]
    c = a["checks"]
    assert c["markers_verified"] == 54 and c["c07_best_responses"] == 648
    assert c["c07_deviation_training_episodes"] == 56160
    assert c["baseline_bit_identical_to_c06"] == "54/54"


def test_c07_headline_numbers():
    import analyse_c07 as A
    o = A.analyse()
    b = o["budget"]
    assert round(b["nashgat"]["S_init0_by_budget_mean"]["200"], 1) == 134.8
    assert round(b["mappo"]["S_init0_by_budget_mean"]["200"], 1) == 174.4
    assert all(b[m]["runs_with_S_increasing_at_every_step"] == 3 for m in A.METHODS)
    assert o["method_order_same_in_all_conditions"]
    assert all(v["order_low_to_high"] == ["ippo", "nashgat", "mappo"] for v in o["method_order"].values())
