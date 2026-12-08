"""c05_reward_mixing, c08_ablations, c10_communication: the audit and the headline numbers recompute from the
imported results (no simulation)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/revision"))
COLAB = ROOT / "results/revision/colab/commit_128ae4c022"
pytestmark = pytest.mark.skipif(not all((COLAB / c / "MANIFEST.json").exists() for c in
                                        ("c05_reward_mixing", "c08_ablations", "c10_communication")),
                                reason="c05/c08/c10 results not imported")


def test_audit_passes_with_the_protocol_counts():
    import analyse_c05_c08_c10 as A
    a = A.audit()
    assert a["ok"], a["problems"][:5]
    c = a["checks"]
    assert c["c05_reward_mixing: n_markers"] == 40 and c["c08_ablations: n_markers"] == 70
    assert c["c10_communication: n_markers"] == 8 and c["n_training_runs"] == 115
    assert all(c[f"comm_{m}: p = 0 bit-identical to the c04 cross-evaluation in CityFlow (same seeds)"]
               for m in A.GATED)


def test_headline_numbers():
    import analyse_c05_c08_c10 as A
    c08, c05, c10 = A.analyse_c08(), A.analyse_c05(), A.analyse_c10()
    fam = {r["variant"]: r for r in c08["R1_05_ablation_family_att"]}
    assert round(fam["nashgat_no_nash"]["diff_a_minus_b"], 2) == 15.14
    assert fam["nashgat_no_nash"]["p_holm5"] < 0.05
    assert all(not fam[f"nashgat_{v}"]["significant_holm5"] and fam[f"nashgat_{v}"]["equivalent_tost5"]
               for v in ("no_attention", "no_gnn", "static_graph", "no_comm_penalty"))
    b = c05["budget"]["nashgat"]
    assert (round(b["att_250"]["mean"], 2), round(b["att_1000"]["mean"], 2)) == (311.83, 287.77)
    assert c05["budget_between_methods"]["nashgat_minus_mappo"]["at_1000"]["diff"] > 0
    lo = c10["message_loss"]["nashgat"]["change_vs_p0"]["1.0"]
    assert lo["p_tost_margin5"] < 0.05 and lo["t_ci95"][0] < 0 < lo["t_ci95"][1]
    assert c10["traffic_analysis"]["mix_gat_mappo"]["R1_04_agent_stability"]["mean_pairwise_spearman"] > 0.85
