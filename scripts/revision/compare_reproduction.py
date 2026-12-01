"""Compare re-run results with the submitted ones (tag submitted-mathematics-4691211).

    python scripts/revision/compare_reproduction.py <rerun_traffic_dir> [--out report.csv]

<rerun_traffic_dir> has the layout <method>/seed<k>/eval.json produced by
scripts/run_traffic.py. Bit-identical numbers are NOT expected across platforms
(different torch/BLAS builds change floating-point summation order, which changes the
sampled actions); the report gives the differences so that the reproduction can be
judged against the across-seed spread of the original runs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
METRICS = ["avg_travel_time", "avg_waiting_time", "throughput", "J_sum", "comm_per_agent_step"]


def load(d: Path) -> dict:
    return json.loads((d / "eval.json").read_text())["nominal_stochastic"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rerun")
    ap.add_argument("--out", default="")
    ap.add_argument("--orig", default=str(ROOT / "results/traffic"), help="released runs (submitted version)")
    a = ap.parse_args()
    orig_root = Path(a.orig)
    rows = []
    for ev in sorted(Path(a.rerun).glob("*/seed*/eval.json")):
        method, seed = ev.parent.parent.name, ev.parent.name
        o = orig_root / method / seed
        if not (o / "eval.json").exists():
            continue
        new, old = load(ev.parent), load(o)
        spread = {m: np.std([load(p.parent)[m] for p in (orig_root / method).glob("seed*/eval.json")], ddof=1)
                  for m in METRICS}
        for m in METRICS:
            rows.append({"method": method, "seed": seed, "metric": m, "submitted": old[m], "rerun": new[m],
                         "diff": new[m] - old[m], "orig_across_seed_sd": spread[m],
                         "diff_in_seed_sd": (new[m] - old[m]) / spread[m] if spread[m] > 0 else np.nan})
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("no matching method/seed pairs found")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if a.out:
        df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
