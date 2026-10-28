# Reproducibility Checklist

| Item | Status | Where |
|---|---|---|
| Exact data source + commit + SHA-256 | yes | `docs/DATASET_CARD.md`, `results/dataset_validation.json` |
| Data download script | yes | `scripts/fetch_data.sh`, notebook Part 3 |
| Dependency list | yes | `requirements.txt`, `pyproject.toml` |
| Seeds for Python/NumPy/PyTorch, seeded demand perturbations | yes | `nashgat/utils.set_seed`, `EnvConfig.seed` |
| Simulator determinism test | yes | `tests/test_env_and_models.py::test_simulator_is_deterministic` |
| Full hyper-parameters saved per run | yes | `results/traffic/<method>/seed<k>/config.json` |
| Equal training budget for all methods | yes | 250 episodes × 3,600 s, identical evaluation and BR budgets (`scripts/launch_grid.py`) |
| Mathematical validation tests (NE, NashConv, Prop. 3, Prop. 4) | yes | `tests/test_games.py` |
| Unit tests (simulator conservation, graph batching, every method updates) | yes | `tests/test_env_and_models.py` |
| CI | yes (written, not yet run on GitHub) | `.github/workflows/tests.yml` |
| Ablation and sweep scripts | yes | `scripts/launch_grid.py` (`ABLATIONS`, `SWEEPS`) |
| Results regeneration | yes | `python scripts/launch_grid.py && python scripts/aggregate.py` |
| Exact-game experiments | yes | `scripts/run_graphical_games.py` |
| Colab notebook (self-contained) | yes | `notebooks/NashGAT_MARL_Research.ipynb` (built by `scripts/build_notebook.py`) |
| Hardware / wall time per run reported | yes | `train_time_s` in `results/tables/summary_all_methods.csv`; local CPU Intel Core Ultra 5 235H, 10 parallel jobs |
| CityFlow results | **pending**; run in Colab | notebook, `BACKEND="cityflow"` |
| Separation of verified findings, hypotheses and pending items | yes | `docs/EXPERIMENTS.md`, `docs/RESEARCH_GAP.md` |
