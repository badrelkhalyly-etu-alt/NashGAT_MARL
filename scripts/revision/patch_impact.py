"""Impact of the deterministic-v1 CityFlow patch on aggregate traffic metrics (campaign c02_determinism).

    python scripts/revision/patch_impact.py --stock <c03 rules.json> --patched <rules_patched.json> \
        [--probe <determinism_probe.json>] --out <patch_impact.json>

The c03 rule-based runs (FixedTime and MaxPressure on six demands, commit 8035f7e) used the
STOCK CityFlow build. c02_determinism repeats exactly these runs with the installed
deterministic-v1 build (sim_validation.py rules). This script joins the two on (simulator,
demand, controller) and reports the patched-minus-stock difference of every harmonised
metric. QueueSim rows are a control: QueueSim does not use CityFlow, so any QueueSim
difference reveals a change of code or data between the two commits, not a patch effect.
The determinism probe's open-loop comparison (stock-vs-stock and patched-vs-stock across
processes) is copied in when given. Descriptive only: no test, no threshold, no pass/fail.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

METRICS = ["avg_travel_time", "att_completed", "delay_completed", "avg_wait_all", "n_completed", "n_in_network",
           "n_entry_backlog", "mean_halting", "mean_backlog", "spillback_frac", "max_occupancy"]


def compare(stock: dict, patched: dict) -> dict:
    key = lambda r: (r["backend"], r["demand"], r["controller"])  # noqa: E731
    s = {key(r): r for r in stock["rows"]}
    p = {key(r): r for r in patched["rows"]}
    rows = []
    for k in sorted(set(s) & set(p)):
        row = {"backend": k[0], "demand": k[1], "controller": k[2]}
        for m in METRICS:
            if m in s[k] and m in p[k]:
                row[f"{m}_stock"] = s[k][m]
                row[f"{m}_patched"] = p[k][m]
                row[f"{m}_diff"] = p[k][m] - s[k][m]
        rows.append(row)
    out = {"rows": rows, "missing_in_patched": sorted(map(list, set(s) - set(p))),
           "missing_in_stock": sorted(map(list, set(p) - set(s)))}
    for b in ("cityflow", "queuesim"):
        br = [r for r in rows if r["backend"] == b and "avg_travel_time_diff" in r]
        if br:
            out[f"{b}_max_abs_att_diff"] = max(abs(r["avg_travel_time_diff"]) for r in br)
            out[f"{b}_max_abs_completed_diff"] = max(abs(r.get("n_completed_diff", 0)) for r in br)
            out[f"{b}_identical_att"] = all(r["avg_travel_time_diff"] == 0 for r in br)
    out["queuesim_control_unchanged"] = out.get("queuesim_identical_att")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock", required=True)
    ap.add_argument("--patched", required=True)
    ap.add_argument("--probe", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rep = {"stock_source": a.stock, "stock_build": "stock (CityFlow 81ee0f4, pybind11 v2.13.6), commit 8035f7e",
           "patched_source": a.patched, **compare(json.loads(Path(a.stock).read_text()),
                                                  json.loads(Path(a.patched).read_text()))}
    if a.probe and Path(a.probe).exists():
        rep["open_loop_probe"] = json.loads(Path(a.probe).read_text()).get("aggregate_impact")
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("rows", "open_loop_probe")}, indent=1))


if __name__ == "__main__":
    main()
