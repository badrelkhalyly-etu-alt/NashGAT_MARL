"""c12_operating_regimes: audit, integrity rule (deviation D1) and headline numbers recompute from the
imported results (no simulation)."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/revision"))
C12 = ROOT / "results/revision/colab/commit_f8a7a5dd21/c12_operating_regimes"
pytestmark = pytest.mark.skipif(not (C12 / "MANIFEST.json").exists(), reason="c12 results not imported")


@pytest.fixture(scope="module")
def data():
    import analyse_c12 as A
    return A.load(C12)


@pytest.fixture(scope="module")
def man():
    return json.loads((ROOT / "revision/C12_SOURCE_MANIFEST.json").read_text())


def test_integrity_accepts_float_and_bool_flags(data, man):
    import analyse_c12 as A
    info = A.check_integrity(data, man)
    assert info["same_vehicles_all_controllers"] and info["conditions"] == 20


@pytest.mark.parametrize("field,value", [("conservation_ok", 0.0), ("conservation_ok", False),
                                         ("conservation_ok", 0.9), ("schedule_mismatch", 1.0)])
def test_integrity_still_rejects_a_failed_episode(data, man, field, value):
    import analyse_c12 as A
    bad = copy.deepcopy(data)
    bad["learned"]["nashgat"][0]["noise_0"][0][field] = value
    with pytest.raises(A.IntegrityError):
        A.check_integrity(bad, man)
    bad = copy.deepcopy(data)
    bad["rules"]["fail_4-7"]["maxpressure"][3][field] = value
    with pytest.raises(A.IntegrityError):
        A.check_integrity(bad, man)


def test_headline_numbers(data, man):
    import analyse_c12 as A
    X = A.per_run(data)
    F = A.families(X)
    counts = {k: sum(t["class"] == k for t in F["P_absolute"])
              for k in ("better_practical", "better_below_threshold", "not_significant", "worse")}
    assert counts == {"better_practical": 23, "better_below_threshold": 1, "not_significant": 25, "worse": 71}
    P = {(t["condition"], t["vs"]): t for t in F["P_absolute"]}
    assert P[("noise_0.3", "maxpressure")]["class"] == "better_practical"
    assert P[("noise_0.2", "maxpressure")]["class"] == "not_significant"
    assert all(P[(c["name"], "ippo")]["class"] in ("worse", "not_significant") for c in A.D.all_conditions())
    assert round(float(X["learned"]["nashgat"]["noise_0.5"].mean()), 2) == 340.62
    assert round(float(X["rules"]["maxpressure"]["noise_0.5"].mean()), 2) == 362.52


def test_audit_passes():
    if not (ROOT / "data/raw/colight/.git").exists():
        pytest.skip("CoLight repository not present")
    import audit_c12 as U
    res, rules = U.load_all()
    a = U.audit(res, rules)
    assert a["ok"], [c for c in a["checks"] if not c["ok"]]
