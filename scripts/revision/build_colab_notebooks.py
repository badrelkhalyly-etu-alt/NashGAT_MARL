"""Generate the revision Colab notebooks (notebooks/colab/*.ipynb).

Notebooks contain NO research code: they mount Drive, clone a pinned revision of
this repository, bootstrap the environment (scripts/revision/colab_bootstrap.sh) and
call repository scripts. Edit this file, not the notebooks.

    python scripts/revision/build_colab_notebooks.py
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "notebooks/colab"
REPO = "https://github.com/badrelkhalyly-etu-alt/NashGAT_MARL"
BRANCH = "major-revision-mathematics-4691211"


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def header(title: str, purpose: str, runtime: str) -> list:
    return [
        md(f"""# {title}

**Manuscript mathematics-4691211 — major revision.** {purpose}

* **Runtime:** {runtime}
* Results, logs and checkpoints are written to Google Drive (`DRIVE_DIR`). If the session disconnects,
  **re-run all cells**: finished jobs are skipped and interrupted trainings resume from their checkpoints.
* This notebook contains no research code; it only calls scripts of the pinned repository revision."""),
        code(f"""# --- parameters -------------------------------------------------------------
REPO_URL = "{REPO}"
REF = "{BRANCH}"   # for confirmatory campaigns use the frozen tag, e.g. "protocol-frozen-v1"
DRIVE_DIR = "/content/drive/MyDrive/NashGAT_revision"
WORKERS = None     # None = one process per vCPU"""),
        code("""from google.colab import drive
drive.mount("/content/drive")
import os, subprocess
os.makedirs(DRIVE_DIR, exist_ok=True)
if not os.path.isdir("/content/NashGAT_MARL/.git"):
    subprocess.run(["git", "clone", "-q", REPO_URL, "/content/NashGAT_MARL"], check=True)
os.chdir("/content/NashGAT_MARL")
subprocess.run(["git", "fetch", "-q", "--all", "--tags"], check=True)
subprocess.run(["git", "checkout", "-q", REF], check=True)
subprocess.run(["git", "pull", "-q", "--ff-only"], check=False)  # no-op on a tag
COMMIT = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
print("repository revision:", COMMIT)
assert not subprocess.check_output(["git", "status", "--porcelain"], text=True).strip(), "working tree is not clean\""""),
        code("""# environment: Python 3.10 venv + CityFlow (wheel cached on Drive after the first session) + data
!bash scripts/revision/colab_bootstrap.sh "$DRIVE_DIR"
PY = "/content/venv/bin/python\""""),
    ]


def campaign_cell(name: str) -> object:
    return code(f"""w = f"--workers {{WORKERS}}" if WORKERS else ""
!$PY scripts/revision/run_campaign.py {name} --root "$DRIVE_DIR" $w""")


NOTEBOOKS = {
    "00_environment_and_cityflow_installation": header(
        "00 — Environment and CityFlow installation",
        "Builds CityFlow from the pinned official commit, runs the unit/mathematical tests and a **real** "
        "3600 s CityFlow episode on the original Jinan 3×4 files (FixedTime and MaxPressure), next to QueueSim.",
        "CPU (a GPU brings no benefit: simulator-bound, ~10⁴-parameter networks). ~10 min the first time.") + [
        md("## Tests (unit, mathematical validation, revision regressions)"),
        code("!$PY -m pytest -q -p no:warnings"),
        md("## Real CityFlow episode (smoke test). Fails loudly if CityFlow is missing — no silent fallback."),
        campaign_cell("c00_cityflow_smoke"),
        code("""import json
rep = json.load(open(f"{DRIVE_DIR}/c00_cityflow_smoke/cityflow_smoke.json"))
for r in rep["runs"]:
    print(f"{r['backend']:9s} {r['controller']:12s} ATT {r['avg_travel_time']:7.1f} s  throughput {r['throughput']:5d}  "
          f"sim_s {r['sim_seconds']} decisions {r['decisions']} wall {r['wall_s']} s")"""),
    ],
    "01_reproduction_and_smoke_tests": header(
        "01 — Reproduction of the submitted results and cost benchmark",
        "(1) measures the per-episode cost of every method on QueueSim and CityFlow on *this* runtime, "
        "which fixes the computational budget before any campaign; (2) re-runs seed 0 of the five main "
        "methods with the original protocol (QueueSim, 250 episodes, best response on agents 0, 1, 5) and "
        "compares with the submitted numbers.",
        "CPU, high-RAM if available. Benchmark ≈ 5 min; reproduction ≈ 1 h with ≥ 5 vCPUs.") + [
        md("## 1. Cost benchmark on this runtime"),
        campaign_cell("c01_benchmark"),
        code("""import json, pandas as pd
for b in ("queuesim", "cityflow"):
    r = json.load(open(f"{DRIVE_DIR}/c01_benchmark/benchmark_{b}.json"))
    print(b, "| cpus:", r["cpu_count"], "| python", r["python"])
    display(pd.DataFrame(r["methods"]).T[["wall_s", "sim_s", "update_s", "actor_params", "est_hours_250_episodes"]])"""),
        md("## 2. Reproduction of seed 0 (original protocol)"),
        campaign_cell("c01_reproduction_seed0"),
        code("""!$PY scripts/revision/compare_reproduction.py "$DRIVE_DIR/c01_reproduction_seed0" --out "$DRIVE_DIR/c01_reproduction_seed0/comparison.csv\""""),
        md("""## 3. Bring the results back
Download `DRIVE_DIR/c01_benchmark` and `DRIVE_DIR/c01_reproduction_seed0` (or sync Drive locally), then locally:
```
python scripts/revision/import_colab_results.py <path>/c01_benchmark
python scripts/revision/import_colab_results.py <path>/c01_reproduction_seed0 --no-checkpoints
```"""),
    ],
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook(cells=cells)
        nb.metadata["colab"] = {"provenance": [], "name": f"{name}.ipynb"}
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
        nbf.validate(nb)
        nbf.write(nb, OUT / f"{name}.ipynb")
        print("wrote", (OUT / f"{name}.ipynb").relative_to(ROOT))


if __name__ == "__main__":
    main()
