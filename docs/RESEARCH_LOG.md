# Research Log

Chronological record of decisions, failed attempts and methodological changes (2026-10-19).

| # | Event | Decision / consequence |
|---|---|---|
| 1 | Workspace empty; Python 3.14, torch 2.11 (CPU build), PyG absent; RTX PRO 1000 GPU present but torch has no CUDA. | Installed `torch_geometric 2.8.1` (pure Python). Kept CPU: the networks are tiny and CPU parallelism over seeds is more efficient. |
| 2 | `pip install cityflow` → no distribution on PyPI. No cmake or C++ compiler on the Windows host. Docker CLI present, but `docker pull cityflowproject/cityflow` failed: the daemon was not running. | **Blocker: CityFlow unavailable locally.** Wrote QueueSim, a separate mesoscopic simulator on the original roadnet/flow files, and a CityFlow backend that runs only in Colab. Results are never pooled. |
| 3 | A scratch file named `inspect.py` shadowed the standard library and broke `import numpy`. | Renamed. No effect on results. |
| 4 | Pilot (80 episodes): IPPO learned much faster than MAPPO and NashGAT; none had converged by 80 episodes. | Raised the budget to 250 episodes per run for every method. |
| 5 | Gap-gradient unit test failed: at `reset()` all agents observe identical vectors, so a shared-parameter actor cannot match 12 different argmax targets. | Test now uses distinct inputs. A second failure showed slow escape from saturated softmax (known for softmax policy gradient), so the test asserts a reduction of the gap rather than exact greedy convergence. |
| 6 | **Writing Prop. 4:** the detached-critic gap regulariser has exactly the gradient of selfish policy improvement. | Confirmed numerically (`test_semi_gradient_gap_equals_reward_mixing`). Contribution C2 was revised to an interpretation plus an evaluation protocol (RESEARCH_GAP.md). Added the full-gradient NashConv learner for the exact games. |
| 7 | The first graphical-game script was too slow: a Python loop over neighbours inside autograd. | Vectorised with a dense `(n, n, m, m)` payoff tensor; equality with the loop is tested. |
| 8 | I stated in DATASET_CARD.md that New York 28×7 was absent from the CoLight repository. `git ls-tree` showed it **is** present. | Corrected the card, downloaded and validated it (196 agents, 0 issues), and use it only for zero-shot evaluation. |
| 9 | The compute session ended mid-grid. Background jobs stopped after 6 complete runs plus 7 runs without the best-response step. | Added `run_br_only.py` and BR-only resume to `launch_grid.py`. Relaunched the grid as a detached OS process. Interrupted runs restart from scratch (no partial checkpoints). |
| 10 | The literature subagent stalled on DBLP rate limits (HTTP 429) and OpenReview bot checks. | Resumed; venues confirmed via iclr.cc, PMLR, NeurIPS and JMLR pages. Unverifiable items were left out of the .bib. |
