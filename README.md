# NashGAT-MARL

**Dynamic graph attention and exploitability-aware multi-agent RL for traffic-signal control.** This is research code: a measurement study that reports negative results alongside positive ones.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/badrelkhalyly-etu-alt/NashGAT_MARL/blob/main/notebooks/NashGAT_MARL_Research.ipynb)

## What this repository contains

| Path | Content |
|---|---|
| `nashgat/` | Python package: CityFlow roadnet parser and validator, **QueueSim** fallback simulator, CityFlow backend, multi-agent environment, dynamic communication graph, GATv2 encoders, actors and critics, unified PPO/MAPPO trainer (IPPO, MAPPO, GNN-MAPPO, Nash-MAPPO, NashGAT-MARL, ablations), approximate best response and sampled NashConv, exact matrix and polymatrix games, statistics, reporting |
| `tests/` | mathematical validation (Nash equilibria, NashConv, Prop. 3 and 4), simulator conservation and determinism, graph batching, every method updates |
| `scripts/` | data download and validation, experiment grid, BR-only resume, rule-based references, exact graphical-game study, aggregation, notebook builder and executor |
| `notebooks/NashGAT_MARL_Research.ipynb` | **self-contained Colab notebook** (`FAST_DEMO` / `FULL_EXPERIMENT`), downloads the real CoLight dataset and tries to build CityFlow |
| `docs/` | `LITERATURE_REVIEW.md`, `RESEARCH_GAP.md`, `DATASET_CARD.md`, `MATHEMATICAL_MODEL.md`, `AI_PATTERNS.md`, `EXPERIMENTS.md`, `RESEARCH_LOG.md`, `REPRODUCIBILITY.md` |
| `paper/` | `manuscript.tex`, `references.bib` (every entry verified, with a provenance comment), `figures/`, `tables/` |
| `results/` | CSV tables, per-run JSON (checkpoints `*.pt` are git-ignored) |

## Quick start (local)

```bash
pip install -r requirements.txt
bash scripts/fetch_data.sh                  # CoLight Jinan 3x4, Hangzhou 4x4, New York 28x7 (original files)
python scripts/validate_dataset.py
python -m pytest -q                          # 67 tests
python scripts/run_traffic.py --method nashgat --seed 0 --episodes 250
python scripts/launch_grid.py --workers 8    # full grid: 5 methods x 5 seeds + ablations/sweeps x 3 seeds
python scripts/run_rule_based.py && python scripts/run_graphical_games.py
python scripts/aggregate.py                  # -> results/tables/*.csv, paper/figures/*
```

## Colab

Open the notebook, set `MODE = "FAST_DEMO"` for a functional check or `"FULL_EXPERIMENT"` for the full protocol, and run all cells. The notebook

1. detects the GPU (the models are small, so CPU is used by default),
2. installs PyTorch Geometric and **builds CityFlow from source**, falling back to QueueSim with a printed warning if the build fails,
3. downloads and validates the real Jinan, Hangzhou and New York files,
4. writes the `nashgat` package from `%%writefile` cells, so the code that runs is exactly the code shown,
5. trains and evaluates all methods with identical budgets, computes statistics, draws the figures, and exports CSV files, configs, BibTeX and an IEEE-style LaTeX draft to `/content/results/`. It can optionally copy checkpoints to Google Drive and downloads a zip at the end.

**Major revision (mathematics-4691211).** Set `MODE = "REVISION"` on a CPU runtime (Python 3.12). It reproduces the paper's released results and then runs the campaigns selected in `REVISION_CAMPAIGNS` (Part 10). Those campaigns run from a git checkout of one pinned commit (`REPO_COMMIT`), recorded in every manifest. With `USE_DRIVE = True`, results, logs and resumable checkpoints go to Google Drive; otherwise they go to local storage, and a ZIP is exported and downloaded at the end, which `RESTORE_ZIP` can restore to resume. Completed jobs are never repeated. Import the ZIP with `python scripts/revision/import_colab_results.py <zip> --no-checkpoints`. CityFlow is built from a pinned commit with an updated pybind11 binding that works on current Colab Python versions; see `revision/SCIENTIFIC_AUDIT.md` (B7, F1–F10). Plans and protocols are in `revision/`.

After editing any module, run `python scripts/build_notebook.py` to keep the notebook in sync. CI checks this.

## Simulators: read before comparing numbers

* **CityFlow** is the benchmark simulator. It could not be built on the development machine (Windows, no C++ toolchain), so CityFlow results come **only** from Colab runs.
* **QueueSim** is a separate mesoscopic point-queue simulator with spill-back. It uses the **original** roadnet and flow files, but its absolute travel times are **not comparable** with CityFlow numbers in the literature. All local results in `results/` are QueueSim results.

## Main findings (QueueSim, Jinan 3×4; details in `docs/EXPERIMENTS.md`)

* **Theory (Prop. 4):** the detached-critic exploitability regulariser has exactly the gradient of selfish policy improvement. In the deep setting, "Nash-aware" training of this form is reward mixing between team and individual rewards. This is verified to 1e-10.
* **Main comparison (5 seeds):** independent PPO is the best learned controller (ATT 269.3 s) and also the least exploitable. MaxPressure is still 4.2 s better. NashGAT-MARL (285.1 s) is not significantly better than MAPPO (288.1 s). It beats the always-on GNN-MAPPO (297.7 s) while sending **68 % fewer messages**.
* **Ablations (3 seeds, indicative):** the regulariser λ is the component that matters, and Prop. 4 explains why: it adds individual credit. Attention, the GNN and the gates have small effects, and the gates save bandwidth. With an MLP critic, λ = 2 is unstable.
* **Exact games:** semi-gradient gap ≡ reward mixing at every λ. The full-gradient NashConv penalty does not reach a better welfare–NashConv frontier, and it lowers welfare when the efficient outcome is already an equilibrium.
* **No welfare-versus-stability tension was observed in this benchmark.**

## Status of claims

| Claim | Status |
|---|---|
| Dataset validity (0 invalid routes, consistent phases and links) | verified by `validate_dataset.py` and tests |
| Props. 1–4 | proved under stated assumptions; Props. 3–4 also checked numerically |
| Traffic comparisons | QueueSim only: 52 runs (5 methods × 5 seeds + 9 variants × 3 seeds); see EXPERIMENTS.md |
| CityFlow results | **pending** (Colab) |
| Novelty | narrow; see RESEARCH_GAP.md. The full texts of the closest works still need checking |
| Scopus indexing and quartiles | **requires verification** (no Scopus access) |

## Data licence

The benchmark files belong to the CoLight authors (https://github.com/wingsweihua/colight). They are downloaded at run time and **not** redistributed here.
